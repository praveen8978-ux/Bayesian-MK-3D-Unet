
from __future__ import annotations

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from matplotlib.figure import Figure
from skimage.measure import marching_cubes


def _validate_inputs(ct_nii, final_mask):
    ct = np.asarray(ct_nii.get_fdata(dtype=np.float32))
    mask = np.asarray(final_mask).astype(bool)

    if ct.ndim != 3 or mask.ndim != 3:
        raise ValueError("CT and mask must both be 3D.")

    if ct.shape != mask.shape:
        raise ValueError(
            f"CT shape {ct.shape} does not match mask shape {mask.shape}."
        )

    if not np.isfinite(ct).all():
        raise ValueError("CT contains invalid intensity values.")

    return ct, mask


def _choose_slices(mask):
    coords = np.argwhere(mask)

    if len(coords) == 0:
        center = np.asarray(mask.shape) // 2
    else:
        center = np.rint(coords.mean(axis=0)).astype(int)

    center = np.clip(center, 0, np.asarray(mask.shape) - 1)

    return tuple(int(v) for v in center)


def create_orthogonal_overlay(
    ct_nii,
    final_mask,
    window=(-150.0, 250.0),
) -> Figure:

    ct, mask = _validate_inputs(ct_nii, final_mask)

    x, y, z = _choose_slices(mask)
    vmin, vmax = window

    planes = [
        ("Axial", ct[:, :, z].T, mask[:, :, z].T),
        ("Coronal", ct[:, y, :].T, mask[:, y, :].T),
        ("Sagittal", ct[x, :, :].T, mask[x, :, :].T),
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        constrained_layout=True,
    )

    for ax, (title, image, overlay) in zip(axes, planes):
        ax.imshow(
            image,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            origin="lower",
        )

        if overlay.any():
            rgba = np.zeros((*overlay.shape, 4), dtype=np.float32)
            rgba[overlay] = (1.0, 0.12, 0.12, 0.72)

            ax.imshow(
                rgba,
                origin="lower",
                interpolation="nearest",
            )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        "AI-highlighted candidate region — red overlay"
        if mask.any()
        else "No candidate voxels detected",
    )

    return fig


def create_3d_surface(
    ct_nii,
    final_mask,
    max_faces=120000,
):

    _, mask = _validate_inputs(ct_nii, final_mask)

    fig = go.Figure()

    if not mask.any():
        fig.add_annotation(
            text="No candidate region available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )

        fig.update_layout(height=600)
        return fig

    padded = np.pad(
        mask.astype(np.uint8),
        1,
        mode="constant",
    )

    verts, faces, _, _ = marching_cubes(
        padded,
        level=0.5,
    )

    verts -= 1.0

    homogeneous = np.c_[
        verts,
        np.ones(len(verts)),
    ]

    ras = (
        ct_nii.affine @ homogeneous.T
    ).T[:, :3]

    if len(faces) > max_faces:
        step = int(np.ceil(len(faces) / max_faces))
        faces = faces[::step]

    fig.add_trace(
        go.Mesh3d(
            x=ras[:, 0],
            y=ras[:, 1],
            z=ras[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color="orangered",
            opacity=0.88,
            name="AI-highlighted candidate",
            hovertemplate=(
                "R: %{x:.1f} mm<br>"
                "A: %{y:.1f} mm<br>"
                "S: %{z:.1f} mm"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="3D Candidate-region Reconstruction",
        height=650,
        margin=dict(l=0, r=0, t=55, b=0),
        scene=dict(
            xaxis_title="R (mm)",
            yaxis_title="A (mm)",
            zaxis_title="S (mm)",
            aspectmode="data",
        ),
        showlegend=False,
    )

    return fig
