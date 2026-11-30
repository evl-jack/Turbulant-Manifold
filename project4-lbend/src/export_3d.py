"""Visualization-only circular sweep; this is not a 3D CFD solution."""
import numpy as np


def sweep(mesh, state=None, segments=24):
    if segments < 8:
        raise ValueError("At least eight circumferential segments required")
    inner, outer = np.asarray(mesh.inner), np.asarray(mesh.outer)
    center = .5*(inner+outer)
    radius = .5*np.linalg.norm(outer-inner, axis=1)
    tangent = np.gradient(center, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0], np.zeros(len(tangent))]
    # Planar centerline: constant binormal prevents frame twisting.
    binormal = np.array([0., 0., 1.])
    theta = 2*np.pi*np.arange(segments)/segments
    radial = np.cos(theta)[None, :, None]*normal[:, None]+np.sin(theta)[None, :, None]*binormal
    positions = np.c_[center, np.zeros(len(center))][:, None]+radius[:, None, None]*radial
    a = (np.arange(len(center)-1)[:, None]*segments+np.arange(segments)[None]).ravel()
    b = (a//segments)*segments+(a+1)%segments
    c, d = a+segments, b+segments
    # Winding faces outward: axial tangent x increasing angle = outward.
    indices = np.stack((a, b, c, b, d, c), -1).reshape(-1, 3)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]/mesh.spec.D
    fields = None
    if state is not None:
        w = np.asarray(state).reshape((*mesh.spec.shape, 4))
        # Map the circular ring to its planar diameter coordinate. This
        # interpolates the 2D cross-section, rather than painting no-slip wall
        # velocity (zero everywhere) onto the complete circular surface.
        direction = (outer-inner)/(2*radius[:, None])
        projection = np.sum(normal[:, :2]*direction, axis=1)
        eta = .5*(1+projection[:, None]*np.cos(theta)[None])
        grid_eta = np.linalg.norm(np.asarray(mesh.grid)-inner[:, None], axis=2)/(2*radius[:, None])
        interpolated = np.stack([np.stack([np.interp(eta[i], grid_eta[i], w[i, :, k])
                                          for k in range(4)], -1) for i in range(len(center))])
        speed = np.linalg.norm(interpolated[..., :2], axis=-1)
        pressure = interpolated[..., 2]
        fields = dict(velocity=speed.ravel().tolist(), pressure=pressure.ravel().tolist(),
                      total_pressure=(pressure+.5*speed**2).ravel().tolist())
    return dict(positions=positions.reshape(-1, 3).tolist(), indices=indices.ravel().tolist(),
                axial_station=np.repeat(s, segments).tolist(),
                diameter=np.repeat(2*radius, segments).tolist(), fields=fields,
                circumferential_segments=segments,
                field_mapping="2D diameter interpolation onto a visualization-only 3D circular sweep")
