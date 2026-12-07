"""Produce a two-panel SVG and machine-readable efficiency table without a graphics dependency."""

import csv
from math import ceil
from xml.sax.saxutils import escape


COLUMNS = ('distance_mm','G4_seconds','WarpX_seconds','G4_peak_GiB','WarpX_peak_GiB',
           'E_percent','Ez_percent','B_percent','full_electric_gate_pass','strict_particle_count_gate',
           'pre_first_change_frames','clean_GPU_timing','valid_full_window_timed_comparison',
           'timing_G4_method','WarpX_arena_configuration')


def write_outputs(out, rows, pending):
    items = sorted(rows,key=lambda r:r['distance_mm'])
    with (out/'DISTANCE_EFFICIENCY.csv').open('w',encoding='utf-8',newline='') as handle:
        table=csv.DictWriter(handle,fieldnames=COLUMNS,extrasaction='ignore')
        table.writeheader()
        for row in items:
            values={f'{name}_percent': None if row[f'{name}_relative_L2'] is None
                    else 100*row[f'{name}_relative_L2'] for name in ('E','Ez','B')}
            table.writerow(dict(row,**values))
    pair=None
    qualified=[r for r in items if r['valid_full_window_timed_comparison']]
    for right in qualified:
        smaller=[left for left in qualified if left['distance_mm']<right['distance_mm']
                 and left['G4_seconds']-left['WarpX_seconds']>3.]
        if smaller and right['WarpX_seconds']-right['G4_seconds']>3.:
            pair=[smaller[-1]['distance_mm'],right['distance_mm']]
            break
    (out/'DISTANCE_EFFICIENCY.svg').write_text(_plot(items,pending),encoding='utf-8')
    return dict(rows=items,pending=pending,qualified_observed_reversal_bracket_mm=pair,
                bracket_scope=('Two sampled points passing E/Ez, count and GPU sampling gates, ' 
                               'using shared measured G4 source work plus single-receiver replay where stated. '
                               'Each sign must exceed 3 s; WarpX arena configurations remain reported.'),
                magnetic_is_diagnostic=True)


def _plot(rows,pending):
    width,height=1040,555
    min_x,max_x=205,720
    xml=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="DejaVu Sans, Arial, sans-serif" font-size="13" fill="#172341">']

    def text(x,y,s,**styles):
        args=' '.join(f'{k.replace("_","-")}="{v}"' for k,v in styles.items())
        xml.append(f'<text x="{x}" y="{y}" {args}>{escape(s)}</text>')

    text(42,39,'Retarded-field probe distance and computational cost',font_size=23,font_weight='700')
    text(42,62,'V032 + natural half-step + unified G4 versus WarpX, one passive receiver and one common emission window',fill='#4b5874')
    palette={'G4':'#1261a6','WarpX':'#b54b16'}
    for i,(engine,color) in enumerate(palette.items()):
        x=80+i*192
        xml.append(f'<circle cx="{x}" cy="92" r="5" fill="{color}"/>')
        text(x+13,97, 'JefiPIC unified G4' if engine=='G4' else engine)
    xml.append('<circle cx="463" cy="92" r="5" fill="white" stroke="#475a76" stroke-width="2"/>')
    text(476,97,'Diagnostic / timing not qualified')

    for panel,(name,unit,suffix,step) in enumerate((('End-to-end time','s','seconds',50),
                                                   ('Sampled process peak GPU memory','GiB','peak_GiB',10))):
        x0=72+panel*510
        y0,plot_w,plot_h=152,410,266
        values=[r.get(engine+'_'+suffix) for engine in palette for r in rows]
        top=max(step,step*ceil(max(v for v in values if v is not None)/step))

        def scale_x(x):
            return x0+(x-min_x)/(max_x-min_x)*plot_w

        def scale_y(y):
            return y0+plot_h-y/top*plot_h

        text(x0,132,name,font_size=17,font_weight='700')
        for tick in range(0,top+1,step):
            y=scale_y(tick)
            xml.append(f'<path d="M{x0},{y:.1f}h{plot_w}" stroke="#e0e7f0"/>')
            text(x0-9,f'{y+4:.1f}',str(tick),text_anchor='end',fill='#475a76')
        for tick in (224,320,625,650,700):
            x=scale_x(tick)
            tick_level = 19 if tick != 650 else 34
            text(f'{x:.1f}',y0+plot_h+tick_level,str(tick),text_anchor='middle',fill='#475a76')
        xml.append(f'<path d="M{x0},{y0}v{plot_h}h{plot_w}" fill="none" stroke="#667593"/>')
        text(x0+plot_w/2,y0+plot_h+53,'Receiver distance along z (mm)',text_anchor='middle')
        text(x0-34,y0+9,unit,fill='#475a76')
        for engine,color in palette.items():
            measured=[r for r in rows if r.get(engine+'_'+suffix) is not None]
            xy=[(scale_x(r['distance_mm']),scale_y(r[engine+'_'+suffix])) for r in measured]
            if len(xy)>1:
                line=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
                xml.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-opacity=".48" stroke-width="2" stroke-dasharray="4 4"/>')
            for r,(x,y) in zip(measured,xy):
                fill=color if r['valid_full_window_timed_comparison'] else 'white'
                val=r[engine+'_'+suffix]
                xml.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{fill}" stroke="{color}" stroke-width="2"><title>{engine} at {r["distance_mm"]} mm: {val:.3f} {unit}</title></circle>')
    text(42,503,'Dashed lines guide the eye only. Filled points pass electric, particle-count and GPU-activity checks.',fill='#4b5874')
    text(42,522,'New G4 points use measured shared source work plus each receiver replay; archived timings retain their original arena settings.',fill='#4b5874')
    if pending:
        text(42,541,'Unmeasured: '+', '.join(sorted(pending)),fill='#4b5874')
    return '\n'.join(xml+['</g></svg>'])+'\n'
