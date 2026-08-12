import torch


class ViTGradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(module, input, output):

            self.activations = output

            if output.requires_grad:
                output.register_hook(
                    self._save_gradient
                )

        self.target_layer.register_forward_hook(
            forward_hook
        )

    def _save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, image, target_class=None):

        self.activations = None
        self.gradients = None
        
        self.model.zero_grad()

        # Forward
        output = self.model(image)

        if target_class is None:
            target_class = torch.argmax(
                output,
                dim=1
            ).item()

        # Target class score
        score = output[0, target_class]

        # Backward
        score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Activations were not captured."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Gradients were not captured."
            )

        activations = self.activations
        gradients = self.gradients

        # Remove batch dimension
        activations = activations[0]
        gradients = gradients[0]

        # [tokens, channels]
        # -> average gradient over tokens
        weights = gradients.mean(
            dim=0
        )

        # Weighted combination of channels
        cam = torch.sum(
            activations * weights,
            dim=1
        )

        # Remove CLS token
        cam = cam[1:]

        # Reconstruct 14 x 14 patch grid
        cam = cam.reshape(
            14,
            14
        )

        # ReLU
        cam = torch.relu(cam)

        # Normalize
        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:

            cam = (
                cam - cam_min
            ) / (
                cam_max - cam_min
            )

        return cam.detach()