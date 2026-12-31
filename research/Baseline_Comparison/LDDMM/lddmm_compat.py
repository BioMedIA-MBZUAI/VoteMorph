import torch


def modern_rfft(array, dim, onesided=False):
    axes = tuple(range(array.ndim - dim, array.ndim))
    if onesided:
        raise ValueError('This adapter supports full-spectrum FFTs only')
    return torch.fft.fftn(array, dim=axes)


def modern_irfft(array, dim, onesided=False):
    axes = tuple(range(array.ndim - dim, array.ndim))
    if onesided:
        raise ValueError('This adapter supports full-spectrum FFTs only')
    return torch.fft.ifftn(array, dim=axes).real


def legacy_rfft(
    tensor,
    signal_ndim,
    normalized=False,
    onesided=True,
):
    dims = tuple(range(tensor.ndim - signal_ndim, tensor.ndim))
    norm = "ortho" if normalized else "backward"
    transform = torch.fft.rfftn if onesided else torch.fft.fftn
    result = transform(tensor, dim=dims, norm=norm)
    return torch.view_as_real(result)


def legacy_irfft(
    tensor,
    signal_ndim,
    normalized=False,
    onesided=True,
    signal_sizes=None,
):
    spectrum = torch.view_as_complex(tensor.contiguous())
    dims = tuple(range(spectrum.ndim - signal_ndim, spectrum.ndim))
    norm = "ortho" if normalized else "backward"
    sizes = tuple(signal_sizes) if signal_sizes else None

    if onesided:
        return torch.fft.irfftn(spectrum, s=sizes, dim=dims, norm=norm)

    return torch.fft.ifftn(spectrum, s=sizes, dim=dims, norm=norm).real


class LegacyTorch:
    rfft = staticmethod(legacy_rfft)
    irfft = staticmethod(legacy_irfft)

    def __getattr__(self, name):
        return getattr(torch, name)
