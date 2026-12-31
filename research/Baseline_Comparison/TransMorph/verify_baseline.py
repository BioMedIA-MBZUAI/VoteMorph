import argparse
import io


def main(argv=None):
    cli=argparse.ArgumentParser(description='Synthetic forward/backward, pull-warp, Dice and checkpoint checks; no real data needed')
    cli.add_argument('--model',required=True)
    cli.add_argument('--variant')
    cli.add_argument('--device',default='cpu')
    cli.add_argument('--shape',type=int,nargs=3,default=[32,32,32])
    args=cli.parse_args(argv)
    import torch
    from baseline_cli import train_parser
    from baseline_variants import selection
    from baseline_runtime import model_settings,make_model,make_optimizer,training_terms,predict,warp_tensor,soft_dice_loss,load_model_state
    if min(args.shape)<32 or any(n%32 for n in args.shape):
        raise ValueError('Synthetic model shape must contain multiples of 32')
    settings=train_parser(args.model).parse_args(['--variant',args.variant] if args.variant else [])
    family,variant,run_name=selection(args.model,args.variant)
    config=dict(model=family,variant=variant,run_name=run_name,model_revision=1,native_shape=args.shape,padded_shape=args.shape,
                lr=settings.lr,smooth_weight=settings.smooth_weight,dice_weight=2.,dice_chunk_size=2,
                label_ids=[0,1,2],seed=42)
    config.update(model_settings(args.model,settings))
    torch.manual_seed(42)
    device=torch.device(args.device)
    source=torch.rand(1,1,*args.shape,device=device)
    target=torch.rand_like(source)
    labels=torch.zeros_like(source,dtype=torch.long)
    labels[:,:,3:10,3:10,3:10]=1
    labels[:,:,14:20,14:20,14:20]=2
    flow=torch.zeros(1,3,*args.shape,device=device,requires_grad=True)
    torch.testing.assert_close(warp_tensor(source,flow),source,atol=1e-5,rtol=1e-5)
    shift=flow.detach().clone()
    shift[:,0]=1
    torch.testing.assert_close(warp_tensor(source,shift)[:,:,:-1],source[:,:,1:],atol=1e-5,rtol=1e-5)
    dice=soft_dice_loss(flow,labels,torch.roll(labels,1,2),3,2)
    dice.backward()
    assert flow.grad is not None and torch.isfinite(flow.grad).all()
    model=make_model(config,device)
    optimizer=make_optimizer(model,config)
    model.train()
    terms=training_terms(model,source,target,{'moving_labels':labels,'fixed_labels':torch.roll(labels,1,2)},config)
    assert torch.isfinite(terms['loss'])
    terms['loss'].backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(value).all() for value in gradients)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        torch.manual_seed(77)
        expected=predict(model,source,target,config)
    assert expected[1].shape==(1,3,*args.shape) and torch.isfinite(expected[1]).all()
    buffer=io.BytesIO()
    torch.save({'config':config,'state_dict':model.state_dict()},buffer)
    buffer.seek(0)
    payload=torch.load(buffer,map_location='cpu',weights_only=True)
    restored=make_model(payload['config'],device)
    load_model_state(restored,payload['state_dict'])
    restored.eval()
    with torch.no_grad():
        torch.manual_seed(77)
        actual=predict(restored,source,target,config)
    for a,b in zip(expected,actual): torch.testing.assert_close(a,b)
    print(f'{args.model}: forward, backward, Dice gradient, pull direction and checkpoint checks passed on {device}')


if __name__=='__main__':
    main()
