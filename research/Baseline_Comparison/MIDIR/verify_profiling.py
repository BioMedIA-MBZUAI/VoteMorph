import argparse
import math


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check GMAC formulas, attention coverage, RNG restoration and CUDA memory reporting')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    import torch
    from model_profile import MacCounter, reset_memory, memory_stats, preserve_rng
    device = torch.device(args.device)
    cases = [
        (torch.nn.Conv3d(2, 3, 3, padding=1, bias=False).to(device), torch.randn(1,2,5,5,5,device=device), 20250),
        (torch.nn.Linear(4,3,bias=False).to(device), torch.randn(2,4,device=device), 24),
    ]
    for model, inputs, expected in cases:
        with torch.no_grad(), MacCounter() as counter:
            model(inputs)
        actual = counter.result['gmacs'] * 1e9
        assert math.isclose(actual, expected, abs_tol=1e-5), (actual, expected, counter.result)
    q = torch.randn(2,3,5,4,device=device)
    with MacCounter() as counter:
        scores = q @ q.transpose(-1,-2)
        output = torch.softmax(scores,dim=-1) @ q
    assert math.isclose(counter.result['gmacs'] * 1e9, 1200, abs_tol=1e-5), counter.result
    assert counter.result['uncounted_operator_calls']
    torch.manual_seed(42)
    expected = torch.rand(10,device=device)
    torch.manual_seed(42)
    with preserve_rng(device):
        torch.rand(50,device=device)
    torch.testing.assert_close(torch.rand(10,device=device),expected)
    with MacCounter(False) as disabled:
        torch.rand(2,device=device)
    assert disabled.result['gmacs'] is None
    reset_memory(device)
    allocation = torch.zeros(1024,1024,device=device)
    memory = memory_stats(device)
    if device.type == 'cuda':
        assert memory['peak_reserved_gib'] >= memory['peak_allocated_gib'] > 0
    else:
        assert memory['peak_allocated_gib'] is None
    print(f'Profiling checks passed on {device}: Conv3d, linear, attention, RNG and memory reporting')


if __name__ == '__main__':
    main()
