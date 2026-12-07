"""Publish the closed scattered Yee flux on the existing normalized B1 rows."""

import numpy as np

from common import QualityFailure


FLUX_COLUMNS = (
    'stock_two_layer_total_charge', 'single_layer_total_charge',
    'incident_wall_flux', 'scattered_yee_flux', 'scattered_volume_divergence',
    'absolute_scattered_yee_flux', 'charge_transfer_abs_defect',
    'charge_transfer_gate_ratio',
)


def publish_closed_charge(stock, pending, area):
    """Change only sigma, using the closed flux sampled at the stock frame's E time."""
    if pending.sigma.shape != stock[:, 0].shape:
        raise QualityFailure('Closed Yee charge shape differs from the native surface rows')
    candidate = stock.copy()
    candidate[:, 0] = pending.sigma
    if not np.array_equal(candidate[:, 1:], stock[:, 1:]):
        raise QualityFailure('Changing sigma modified native surface K')
    total = float(pending.sigma @ area)
    scale = pending.absolute_scattered_flux + float(np.abs(pending.sigma) @ area)
    defect = abs(total - pending.incident_flux - pending.scattered_flux)
    tolerance = 5e-14 * scale
    if defect > tolerance or not np.isfinite(candidate).all():
        raise QualityFailure('Closed Yee conservative surface transfer failed')
    return candidate, (float(stock[:, 0] @ area), total, pending.incident_flux,
                       pending.scattered_flux, pending.volume_flux,
                       pending.absolute_scattered_flux, defect,
                       defect / tolerance if tolerance > 0. else 0.)
