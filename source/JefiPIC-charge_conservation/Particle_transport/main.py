import cupy as cp
import numpy as np
from .cuda_kernels import *

class pic_transport():
    def __init__(self, pos, velocity, u, dt, charges, number_charges, masses, 
                 x_left_bound, y_left_bound, z_left_bound, 
                 nx, ny, nz, dx, dy, dz, 
                 initial_velocity, initial_u, c, 
                 use_periodic, use_reflective):
        '''
        params
        ======
        pos: {0: of shape [number of particles, 3], 1: of shape [number of particles, 3]}
        velocity: {0: of shape [number of particles, 3], 1: of shape [number of particles, 3]}
        u: {0: of shape [number of particles, 3], 1: of shape [number of particles, 3]}
        dt: the time step of the evolution
        number_charges: each particle represent how many particles, of shape [number of particle species]
        charges: of shape [number of particle species]
        masses: of shape [number of particle species]
        '''
        
        # 将所有粒子数据转移到GPU
        self.pos = {}
        self.velocity = {}
        self.u = {}
        
        for i_key in pos.keys():
            self.pos[i_key] = cp.array(pos[i_key])
            self.velocity[i_key] = cp.array(velocity[i_key])
            self.u[i_key] = cp.array(u[i_key])
        # 用于基于轨迹的电流沉积：保存上一步粒子位置
        self.pos_old = {k: v.copy() for k, v in self.pos.items()}
        
        # 存储物理参数
        self.dt = dt
        self.masses = masses
        self.charges = charges
        self.number_charges = number_charges
        self.initial_velocity = initial_velocity
        self.initial_u = initial_u
        self.c = c
        
        # 存储计算域参数
        self.left_bound_x = x_left_bound
        self.left_bound_y = y_left_bound
        self.left_bound_z = z_left_bound
        
        # 计算右边界
        self.right_bound_x = x_left_bound + nx * dx
        self.right_bound_y = y_left_bound + ny * dy
        self.right_bound_z = z_left_bound + nz * dz
        
        # 存储网格参数
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        # 存储边界条件设置 - 确保它们是正确的格式
        self.use_periodic = self._normalize_boundary_conditions(use_periodic)
        self.use_reflective = self._normalize_boundary_conditions(use_reflective)
        
        # CUDA配置
        self.threadsperblock = 32
        
        # 预计算常量（提高性能）
        self.cell_volume = dx * dy * dz
        self.inv_cell_volume = 1.0 / self.cell_volume
        
    def _normalize_boundary_conditions(self, boundary_cond):
        """标准化边界条件参数格式"""
        if isinstance(boundary_cond, (list, tuple)):
            if len(boundary_cond) >= 3:
                return np.array([bool(boundary_cond[0]), bool(boundary_cond[1]), bool(boundary_cond[2])], dtype=np.bool_)
            else:
                # 如果长度不足3，扩展为3维数组
                result = np.zeros(3, dtype=np.bool_)
                for i in range(min(len(boundary_cond), 3)):
                    result[i] = bool(boundary_cond[i])
                return result
        elif isinstance(boundary_cond, (bool, np.bool_)):
            # 如果是单个布尔值，创建3个方向都相同的数组
            return np.array([bool(boundary_cond), bool(boundary_cond), bool(boundary_cond)], dtype=np.bool_)
        elif isinstance(boundary_cond, np.ndarray):
            if boundary_cond.ndim == 0:  # 标量数组
                val = bool(boundary_cond.item())
                return np.array([val, val, val], dtype=np.bool_)
            elif boundary_cond.ndim == 1:
                if len(boundary_cond) >= 3:
                    return np.array([bool(boundary_cond[0]), bool(boundary_cond[1]), bool(boundary_cond[2])], dtype=np.bool_)
                else:
                    result = np.zeros(3, dtype=np.bool_)
                    for i in range(min(len(boundary_cond), 3)):
                        result[i] = bool(boundary_cond[i])
                    return result
        else:
            # 默认情况
            return np.array([False, False, False], dtype=np.bool_)
    
    def _calculate_grid_config(self, num_particles):
        """计算CUDA网格配置（内部辅助函数）"""
        return (num_particles + (self.threadsperblock - 1)) // self.threadsperblock
    
    def proceed_one_step(self, Ex, Ey, Ez, Bx, By, Bz, dx, dy, dz, nx, ny, nz, field_order):
        '''
        electric_field: on GPU from JefiGPU, of shape [nx, ny, nz, 3]
        magnetic_field: on GPU from JefiGPU, of shape [nx, ny, nz, 3]
        '''
        
        # 将电场和磁场重塑为正确形状（一次性完成，避免重复重塑）
        Ex_reshaped = Ex.reshape([nx, ny, nz])
        Ey_reshaped = Ey.reshape([nx, ny, nz])
        Ez_reshaped = Ez.reshape([nx, ny, nz])
        Bx_reshaped = Bx.reshape([nx, ny, nz])
        By_reshaped = By.reshape([nx, ny, nz])
        Bz_reshaped = Bz.reshape([nx, ny, nz])
        
        # 遍历所有粒子种类
        for i_species in self.pos.keys():
            # 获取当前种类的粒子数
            num_particles = len(self.pos[i_species])
            # 保存推进前的位置，用于下一步的电流沉积（Esirkepov-like）
            self.pos_old[i_species] = self.pos[i_species].copy()
            
            # 计算网格配置
            blockspergrid = self._calculate_grid_config(num_particles)
            
            # 为粒子分配电磁场内存
            particle_EM = cp.zeros([num_particles, 6])
            
            # 获取当前种类的物理参数
            mass = self.masses[i_species]
            charge = self.charges[i_species]
            
            # 仅处理已定义的粒子种类
            if i_species < len(self.masses):
                # 插值电磁场到粒子位置
                find_EM[blockspergrid, self.threadsperblock](
                    num_particles, 
                    self.pos[i_species], 
                    self.velocity[i_species], 
                    nx, ny, nz,
                    Ex_reshaped, Ey_reshaped, Ez_reshaped,
                    Bx_reshaped, By_reshaped, Bz_reshaped,
                    dx, dy, dz, 
                    mass, charge, self.dt, 
                    self.left_bound_x, self.left_bound_y, self.left_bound_z,
                    self.right_bound_x, self.right_bound_y, self.right_bound_z,
                    particle_EM, field_order
                )
                
                # 分别提取各方向的边界条件，并确保是标量
                use_reflective_x = np.bool_(self.use_reflective[0] if len(self.use_reflective) > 0 else False)
                use_reflective_y = np.bool_(self.use_reflective[1] if len(self.use_reflective) > 1 else False)
                use_reflective_z = np.bool_(self.use_reflective[2] if len(self.use_reflective) > 2 else False)
                
                use_periodic_x = np.bool_((self.use_periodic[0] if len(self.use_periodic) > 0 else False))
                use_periodic_y = np.bool_(self.use_periodic[1] if len(self.use_periodic) > 1 else False)
                use_periodic_z = np.bool_((self.use_periodic[2] if len(self.use_periodic) > 2 else False))
                
                # 更新粒子信息（位置、速度）
                update_particle_info[blockspergrid, self.threadsperblock](
                    num_particles,
                    self.pos[i_species],
                    self.velocity[i_species],
                    self.u[i_species],
                    nx, ny, nz, dx, dy, dz,
                    mass, charge, self.dt,
                    self.left_bound_x, self.left_bound_y, self.left_bound_z,
                    self.right_bound_x, self.right_bound_y, self.right_bound_z,
                    particle_EM, field_order,
                    self.initial_velocity, self.initial_u, self.c,
                    use_reflective_x, use_reflective_y, use_reflective_z,
                    use_periodic_x, use_periodic_y, use_periodic_z
                )
        return particle_EM
    
    def evaluate_rho_J(self, dx, dy, dz, nx, ny, nz, particle_order):
        '''
        计算电荷密度和电流密度
        '''
        
        # 初始化输出数组
        output_rho = cp.zeros([nx, ny, nz])
        output_Jx = cp.zeros([nx, ny, nz])
        output_Jy = cp.zeros([nx, ny, nz])
        output_Jz = cp.zeros([nx, ny, nz])
        
        # 遍历所有粒子种类
        for i_species in self.pos.keys():
            if i_species >= len(self.charges):
                continue
                
            num_particles = len(self.pos[i_species])
            blockspergrid = self._calculate_grid_config(num_particles)
            
            # 为当前种类创建临时数组
            rho_temp = cp.zeros([nx, ny, nz])
            Jx_temp = cp.zeros([nx, ny, nz])
            Jy_temp = cp.zeros([nx, ny, nz])
            Jz_temp = cp.zeros([nx, ny, nz])
            
            # ρ: 仍使用 CIC/TSC 形函数沉积在网格中心
            deposit_rho[blockspergrid, self.threadsperblock](
                num_particles,
                self.pos[i_species],
                dx, dy, dz, nx, ny, nz,
                self.charges[i_species],
                rho_temp,
                self.left_bound_x, self.left_bound_y, self.left_bound_z,
                self.right_bound_x, self.right_bound_y, self.right_bound_z,
                particle_order
            )
            
            # 分别提取各方向的周期性边界条件，并确保是标量
            use_periodic_x = np.bool_(self.use_periodic[0] if len(self.use_periodic) > 0 else False)
            use_periodic_y = np.bool_(self.use_periodic[1] if len(self.use_periodic) > 1 else False)
            use_periodic_z = np.bool_(self.use_periodic[2] if len(self.use_periodic) > 2 else False)
            
            # J: 使用"基于轨迹的电流沉积"（位移/ dt，取轨迹中点做权重）
            deposit_J_from_displacement[blockspergrid, self.threadsperblock](
                num_particles, self.pos_old[i_species], self.pos[i_species], self.dt, 
                dx, dy, dz, nx, ny, nz, self.charges[i_species], 
                Jx_temp, Jy_temp, Jz_temp, 
                self.left_bound_x, self.left_bound_y, self.left_bound_z, 
                self.right_bound_x, self.right_bound_y, self.right_bound_z, 
                particle_order,
                use_periodic_x,  # x方向
                use_periodic_y,  # y方向
                use_periodic_z   # z方向
            )
            # 累加到总输出
            output_rho += rho_temp
            output_Jx += Jx_temp
            output_Jy += Jy_temp
            output_Jz += Jz_temp
        
        # 转换为物理密度（除以网格体积）
        inv_dv = 1.0 / (dx * dy * dz)
        return output_rho * inv_dv, output_Jx * inv_dv, output_Jy * inv_dv, output_Jz * inv_dv
    
    def _evaluate_species_nu(self, species_id, dx, dy, dz, nx, ny, nz):
        '''
        计算指定种类的粒子数密度（内部辅助函数）
        '''
        if species_id not in self.pos:
            return cp.zeros([nx, ny, nz])
            
        num_particles = len(self.pos[species_id])
        blockspergrid = self._calculate_grid_config(num_particles)
        
        # 创建临时密度数组
        rho_n = cp.zeros([nx, ny, nz])
        
        # 计算粒子数密度
        find_n_nu[blockspergrid, self.threadsperblock](
            num_particles,
            self.pos[species_id],
            dx, dy, dz,
            self.number_charges[species_id],
            rho_n,
            self.left_bound_x, self.left_bound_y, self.left_bound_z,
            self.right_bound_x, self.right_bound_y, self.right_bound_z
        )
        
        # 转换为物理密度
        return rho_n / (dx * dy * dz)
    
    def evaluate_e_nu(self, dx, dy, dz, nx, ny, nz):
        '''
        计算电子数密度
        '''
        return self._evaluate_species_nu(0, dx, dy, dz, nx, ny, nz)
    
    def evaluate_i_nu(self, dx, dy, dz, nx, ny, nz):
        '''
        计算离子数密度
        '''
        return self._evaluate_species_nu(1, dx, dy, dz, nx, ny, nz)
    
    def evaluate_all_species_nu(self, dx, dy, dz, nx, ny, nz):
        '''
        计算所有种类的粒子数密度
        返回: 字典 {species_id: density}
        '''
        result = {}
        for species_id in self.pos.keys():
            result[species_id] = self._evaluate_species_nu(species_id, dx, dy, dz, nx, ny, nz)
        return result
    
    def get_particle_counts(self):
        '''
        获取各粒子种类的粒子数量
        返回: 字典 {species_id: count}
        '''
        counts = {}
        for species_id in self.pos.keys():
            counts[species_id] = len(self.pos[species_id])
        return counts
    
    def get_domain_bounds(self):
        '''
        获取计算域边界信息
        返回: (left_bounds, right_bounds)
        '''
        left_bounds = (self.left_bound_x, self.left_bound_y, self.left_bound_z)
        right_bounds = (self.right_bound_x, self.right_bound_y, self.right_bound_z)
        return left_bounds, right_bounds