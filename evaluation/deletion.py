import numpy as np
import torch


def build_patch_mask(
    explanation_map,
    delete_ratio,
    patch_size=16,
    image_size=224
):
    """
    Build a binary mask for deleting the most important patches.

    Args:
        explanation_map:
            numpy array or tensor with shape [14, 14]

        delete_ratio:
            fraction of patches to delete, e.g. 0.2

        patch_size:
            ViT patch size

        image_size:
            input image size

    Returns:
        mask:
            torch.Tensor with shape [1, 1, 224, 224]

            1 = keep
            0 = delete
    """

    if isinstance(explanation_map, torch.Tensor):
        explanation_map = (
            explanation_map
            .detach()
            .cpu()
            .numpy()
        )

    explanation_map = np.asarray(
        explanation_map
    )

    flat_scores = explanation_map.flatten()

    num_patches = len(flat_scores)

    num_delete = int(
        num_patches * delete_ratio
    )

    patch_mask = np.ones(
        num_patches,
        dtype=np.float32
    )

    if num_delete > 0:

        important_indices = np.argsort(
            flat_scores
        )[::-1][:num_delete]

        patch_mask[
            important_indices
        ] = 0.0

    grid_size = int(
        np.sqrt(num_patches)
    )

    patch_mask = patch_mask.reshape(
        grid_size,
        grid_size
    )

    pixel_mask = np.repeat(
        np.repeat(
            patch_mask,
            patch_size,
            axis=0
        ),
        patch_size,
        axis=1
    )

    pixel_mask = pixel_mask[
        :image_size,
        :image_size
    ]

    pixel_mask = torch.tensor(
        pixel_mask,
        dtype=torch.float32
    )

    pixel_mask = pixel_mask.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    return pixel_mask


def apply_deletion(
    image_tensor,
    mask,
    baseline=0.0
):
    """
    Apply deletion mask to an already normalized image tensor.

    Args:
        image_tensor:
            [1, 3, 224, 224]

        mask:
            [1, 1, 224, 224]

        baseline:
            replacement value in normalized input space
    """

    mask = mask.to(
        image_tensor.device
    )

    deleted_image = (
        image_tensor * mask
        +
        baseline * (1 - mask)
    )

    return deleted_image


def predict_target_probability(
    model,
    image_tensor,
    target_class
):
    """
    Return probability of the original target class.
    """

    with torch.no_grad():

        output = model(
            image_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

    return probabilities[
        0,
        target_class
    ].item()


def deletion_curve(
    model,
    image_tensor,
    explanation_map,
    target_class,
    ratios=None,
    patch_size=16,
    baseline=0.0
):
    """
    Generate deletion curve.

    Returns:
        ratios
        probabilities
    """

    if ratios is None:

        ratios = np.linspace(
            0.0,
            1.0,
            11
        )

    probabilities = []

    for ratio in ratios:

        mask = build_patch_mask(
            explanation_map,
            delete_ratio=ratio,
            patch_size=patch_size
        )

        deleted_image = apply_deletion(
            image_tensor,
            mask,
            baseline=baseline
        )

        probability = (
            predict_target_probability(
                model,
                deleted_image,
                target_class
            )
        )

        probabilities.append(
            probability
        )

    return (
        np.asarray(ratios),
        np.asarray(probabilities)
    )


def deletion_auc(
    ratios,
    probabilities
):
    """
    Compute deletion AUC using the trapezoidal rule.

    Lower AUC indicates that removing highly ranked
    patches causes the target probability to drop faster.
    """

    auc = np.trapezoid(
        probabilities,
        ratios
    )

    return float(auc)