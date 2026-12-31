import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def executable(directory, name):
    path=Path(directory).expanduser()/name
    if path.is_file() and os.access(path,os.X_OK): return str(path.resolve())
    found=shutil.which(name)
    if found: return found
    raise FileNotFoundError(f'{name} was not found in {directory} or PATH')


def run_command(command, log_path, library_dir=None):
    command=[str(value) for value in command]
    Path(str(log_path)+'.command.json').write_text(json.dumps(command,indent=2))
    env=None
    if library_dir:   # e.g. the CUDA runtime a NiftyReg GPU build links against, kept out of the Python process
        env={**os.environ,'LD_LIBRARY_PATH':os.pathsep.join(filter(None,(library_dir,os.environ.get('LD_LIBRARY_PATH'))))}
    with Path(log_path).open('w') as log:
        result=subprocess.run(command,check=False,stdout=log,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        tail='\n'.join(Path(log_path).read_text(errors='replace').splitlines()[-40:])
        raise RuntimeError(f'{Path(command[0]).name} failed ({result.returncode}). Log: {log_path}\n{tail}')


def lps_field_to_voxel(field, reference):
    ras=np.einsum('ab,ijkb->ijka',np.diag([-1.,-1.,1.]),field)
    return np.einsum('ab,ijkb->aijk',np.linalg.inv(reference.affine[:3,:3]),ras).astype(np.float32)


def ants_flow(ants, fixed, moving, transforms, work, reference):
    transforms=[transforms] if isinstance(transforms,str) else list(transforms)
    path=ants.apply_transforms(fixed=fixed,moving=moving,transformlist=transforms,
                              whichtoinvert=[False]*len(transforms),compose=str(work/'composed_'),singleprecision=True)
    if path is None or not Path(path).is_file(): raise RuntimeError('ANTs did not write a composite displacement')
    field=ants.image_read(str(path)).numpy()
    if field.shape!=(*reference.shape,3) or not np.isfinite(field).all():
        raise ValueError('Invalid ANTs displacement')
    return lps_field_to_voxel(field,reference)


def read_deeds_displacement(path, shape, grid_step):
    from scipy.ndimage import map_coordinates
    coarse_shape=tuple(int(n)//grid_step for n in shape)
    if min(coarse_shape)<1: raise ValueError('Registration grid is too small')
    raw=np.fromfile(path,dtype=np.float32)
    count=int(np.prod(coarse_shape))
    if raw.size!=3*count: raise ValueError(f'Unexpected deeds displacement size: {raw.size}; expected {3*count}')
    coordinates=np.meshgrid(*[np.arange(n,dtype=np.float32)*(c/n) for n,c in zip(shape,coarse_shape)],indexing='ij')
    components=[]
    for component in (1,0,2):
        coarse=raw[component*count:(component+1)*count].reshape(coarse_shape,order='F')
        components.append(map_coordinates(coarse,coordinates,order=1,mode='nearest',prefilter=False))
    field=np.stack(components,axis=-1)
    if not np.isfinite(field).all(): raise ValueError('Nonfinite deeds displacement values')
    return field


def register(model_name, moving, fixed, reference, args, work):
    work=Path(work)
    work.mkdir(parents=True,exist_ok=True)
    if model_name=='NiftyReg':
        import nibabel as nib
        from registration_data import save_volume
        fixed_path,moving_path=work/'fixed_input.nii.gz',work/'moving_input.nii.gz'
        save_volume(fixed,reference,fixed_path)
        save_volume(moving,reference,moving_path)
        cpp=work/'control_points.nii.gz'
        run_command([executable(args.niftyreg_bin,'reg_f3d'),'-ref',fixed_path,'-flo',moving_path,
                     '-be',args.bending_weight,*(['-ssd','0'] if args.similarity=='ssd' else []),
                     '-ln',args.levels,'-maxit',args.max_iterations,
                     '-platf',args.platform,'-gpuid',args.gpu_id,
                     '-res',work/'optimizer_warped.nii.gz','-cpp',cpp],work/'registration.log',os.environ.get('NIFTYREG_LIB'))
        displacement=work/'residual_ras.nii.gz'
        run_command([executable(args.niftyreg_bin,'reg_transform'),'-ref',fixed_path,'-disp',cpp,displacement],work/'displacement.log',
                    os.environ.get('NIFTYREG_LIB'))
        image=nib.load(str(displacement))
        if image.shape!=(*fixed.shape,1,3) or not np.allclose(image.affine,reference.affine,atol=1e-4,rtol=0):
            raise ValueError('NiftyReg displacement is not on the fixed grid')
        ras=image.get_fdata(dtype=np.float32)[...,0,:]
        return np.einsum('ab,ijkb->aijk',np.linalg.inv(reference.affine[:3,:3]),ras).astype(np.float32)
    if model_name=='uniGradICON':
        from registration_data import save_volume
        fixed_path,moving_path=work/'fixed_input.nii.gz',work/'moving_input.nii.gz'
        save_volume(fixed,reference,fixed_path)
        save_volume(moving,reference,moving_path)
        field_path,timing_path=work/'displacement_lps.npy',work/'model_timing.json'
        run_command([args.unigradicon_python,Path(__file__).with_name('unigradicon_pair.py'),'--fixed',fixed_path,'--moving',moving_path,
                     '--modality',args.modality,'--io-iterations',args.io_iterations,'--io-lr',args.io_lr,'--model',args.foundation_model,
                     '--displacement-out',field_path,'--timing-out',timing_path],work/'registration.log')
        field=np.load(field_path)
        if field.shape!=(*fixed.shape,3) or not np.isfinite(field).all(): raise ValueError('Invalid uniGradICON displacement')
        field_path.unlink()   # the evaluation saves the displacement again in the common format
        return lps_field_to_voxel(field,reference)
    from registration_data import ants_module, as_ants
    ants=ants_module()
    fixed_ants,moving_ants=as_ants(fixed,reference),as_ants(moving,reference)
    if model_name=='SyN':
        result=ants.registration(fixed=fixed_ants,moving=moving_ants,type_of_transform='SyNOnly',
                                 initial_transform='Identity',syn_metric=args.syn_metric,
                                 reg_iterations=tuple(args.syn_iterations),grad_step=args.grad_step,
                                 flow_sigma=args.flow_sigma,total_sigma=args.total_sigma,
                                 random_seed=args.seed,outprefix=str(work/'syn_'),singleprecision=True,
                                 write_composite_transform=True,verbose=False)
        return ants_flow(ants,fixed_ants,moving_ants,result['fwdtransforms'],work,reference)
    if model_name=='LDDMM':
        import torch
        import torch_lddmm
        from lddmm_compat import LegacyTorch, modern_rfft, modern_irfft
        torch_lddmm.torch=LegacyTorch()
        torch_lddmm.rfft,torch_lddmm.irfft=modern_rfft,modern_irfft
        device=torch.device(args.device)
        if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('LDDMM CUDA is unavailable')
        gpu_number=(device.index or 0) if device.type=='cuda' else None
        parameters=dict(a=args.a,p=args.p,niter=args.niter,epsilon=args.epsilon,sigma=args.sigma,
                        sigmaR=args.sigmaR,nt=args.nt,v_scale=args.v_scale,do_lddmm=1,do_affine=0,
                        dtype='float',optimizer='gd')
        (work/'optimizer_parameters.json').write_text(json.dumps({**parameters,'intensity_scale':args.intensity_scale},indent=2))
        scale=float(args.intensity_scale)
        model=torch_lddmm.LDDMM(template=np.ascontiguousarray(moving*scale,dtype=np.float32),
                               target=np.ascontiguousarray(fixed*scale,dtype=np.float32),dx=list(fixed_ants.spacing),
                               gpu_number=gpu_number,outdir=str(work)+'/',**parameters)
        with torch.no_grad():
            model.run()
            components=model.computeThisDisplacement()
        local=np.stack(components,axis=0).astype(np.float32)
        if local.shape!=(3,*fixed.shape) or not np.isfinite(local).all():
            raise ValueError('LDDMM returned an invalid displacement')
        return local/np.asarray(fixed_ants.spacing,dtype=np.float32)[:,None,None,None]
    if model_name=='deedsBCV':
        if len(args.grid_spacing)!=len(args.search_radius) or len(args.grid_spacing)!=len(args.quantisation):
            raise ValueError('deeds level parameter lists must have matching lengths')
        spacing=args.isotropic_spacing or min(fixed_ants.spacing)
        if spacing<=0: raise ValueError('Isotropic spacing must be positive')
        registration_fixed=fixed_ants if np.allclose(fixed_ants.spacing,[spacing]*3,atol=1e-5) else ants.resample_image(fixed_ants,(spacing,)*3,use_voxels=False,interp_type=0)
        if min(registration_fixed.shape)<2*max(args.grid_spacing):
            raise ValueError('Image is too small for the deeds grid spacing')
        registration_moving=ants.resample_image_to_target(moving_ants,registration_fixed,interp_type='linear')
        fixed_path,moving_path=work/'deeds_fixed.nii.gz',work/'deeds_moving.nii.gz'
        ants.image_write(registration_fixed,str(fixed_path))
        ants.image_write(registration_moving,str(moving_path))
        prefix=work/'deeds'
        run_command([executable(args.deeds_bin,'deedsBCV'),'-F',fixed_path,'-M',moving_path,'-O',prefix,
                     '-a',args.regularisation,'-G','x'.join(map(str,args.grid_spacing)),
                     '-L','x'.join(map(str,args.search_radius)),'-Q','x'.join(map(str,args.quantisation))],work/'registration.log')
        local=read_deeds_displacement(Path(str(prefix)+'_displacements.dat'),registration_fixed.shape,args.grid_spacing[-1])
        physical=np.einsum('ab,ijkb->ijka',registration_fixed.direction,local*np.asarray(registration_fixed.spacing)).astype(np.float32)
        warp=ants.from_numpy(physical,origin=registration_fixed.origin,spacing=registration_fixed.spacing,
                             direction=registration_fixed.direction,has_components=True)
        path=work/'deeds_residual_lps.nii.gz'
        ants.image_write(warp,str(path))
        return ants_flow(ants,fixed_ants,moving_ants,[str(path)],work,reference)
    raise ValueError(model_name)
