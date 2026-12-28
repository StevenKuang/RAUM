"""Match BA packet rows to source keyframes without assuming Gaussian order."""
import torch


def gaussian_keyframe_indices(frame_ids, gaussian_kf_ids):
    """Return one packet index per Gaussian, in Gaussian array order.

    Correction packets contain all mapped keyframes. Reject missing or repeated
    IDs before changing the map, rather than applying another camera's update.
    Sorting/searching avoids a Gaussians-by-keyframes temporary matrix.
    """
    frame_ids = frame_ids.detach().cpu().reshape(-1)
    gaussian_kf_ids = gaussian_kf_ids.detach().cpu().reshape(-1)
    if not gaussian_kf_ids.numel():
        return torch.empty(0, dtype=torch.long)
    if not frame_ids.numel():
        raise ValueError('Pose update packet has no source keyframes')
    sorted_ids, order = torch.sort(frame_ids)
    if torch.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError('Pose update packet contains duplicate keyframe IDs')
    positions = torch.searchsorted(sorted_ids, gaussian_kf_ids).clamp(max=len(sorted_ids)-1)
    missing = sorted_ids[positions] != gaussian_kf_ids
    if torch.any(missing):
        ids = gaussian_kf_ids[missing].unique().tolist()
        raise ValueError(f'Pose update packet is missing Gaussian source keyframes: {ids[:20]}')
    return order[positions]
