import ast
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training_control import TrainingControl,select_checkpoint,prepare_fresh_directory,validation_uses_labels
from result_schema import atomic_json,filenames,build_summary,read_summary
from console_reporting import BatchProgress,set_run_context
TORCH=importlib.util.find_spec('torch') is not None
NUMPY=importlib.util.find_spec('numpy') is not None


def settings(**changes):
    return dict(dict(scheduler='none',scheduler_patience=1,factor=.5,cooldown=2,min_lr=1e-6,min_delta=1e-4,patience=5,grace=2,monitor='dice',mode='max'),**changes)


class Controls(unittest.TestCase):
    def optimizer(self):
        from types import SimpleNamespace
        return SimpleNamespace(param_groups=[{'lr':.0003}])
    def test_missing_checkpoint_existing_folder_preserves_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'history.csv').write_text('previous');(p/'unknown.bin').write_bytes(b'private')
            self.assertIsNone(select_checkpoint(p,'auto'))
            prepare_fresh_directory(p)
            self.assertEqual(next((p/'previous_attempts').rglob('history.csv')).read_text(),'previous')
            self.assertEqual(next((p/'previous_attempts').rglob('unknown.bin')).read_bytes(),b'private')
    def test_checkpoint_precedence_and_explicit_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'best.pt').write_text('not a real checkpoint')
            self.assertEqual(select_checkpoint(p),p/'best.pt')
            (p/'last.pt').write_text('corrupt last must be selected and loading must fail, not silently fallback')
            self.assertEqual(select_checkpoint(p),p/'last.pt')
            with self.assertRaises(FileNotFoundError):select_checkpoint(p,p/'absent.pt')
            with self.assertRaises(FileExistsError):select_checkpoint(p,None)
    def test_early_stop_and_threshold(self):
        c=TrainingControl(self.optimizer(),settings(patience=2))
        self.assertTrue(c.update(.5)['improved'])
        self.assertFalse(c.update(.50001)['improved'])
        self.assertTrue(c.update(.5)['stop'])
    def test_min_mode_and_resume(self):
        c=TrainingControl(self.optimizer(),settings(mode='min',monitor='loss',patience=2))
        c.update(2);c.update(1);c.update(1)
        restored=TrainingControl(self.optimizer(),settings(mode='min',monitor='loss',patience=2),c.state_dict())
        self.assertEqual(c.update(1),restored.update(1))
    def test_zero_patience_and_nonfinite(self):
        c=TrainingControl(self.optimizer(),settings(patience=0))
        for _ in range(8):c.update(.5)
        self.assertFalse(c.stopped)
        with self.assertRaises(FloatingPointError):c.update(float('nan'))
    def test_scheduler_stopping_conflict_rejected(self):
        with self.assertRaises(ValueError):TrainingControl(self.optimizer(),settings(scheduler='plateau',scheduler_patience=5,patience=5))
    @unittest.skipUnless(TORCH,'PyTorch is required')
    def test_default_schedule_halves_after_four_bad_checks(self):
        import argparse,torch
        from training_control import add_control_arguments,control_settings
        parser=argparse.ArgumentParser();add_control_arguments(parser);args=parser.parse_args([]);args.patience=10
        self.assertEqual((args.scheduler_patience,args.scheduler_cooldown,args.lr_grace),(3,2,2))
        optimizer=torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))],lr=3e-4)
        control=TrainingControl(optimizer,control_settings(args,True));events=[]
        for check in range(1,30):
            event=control.update(.5)
            if event['lr_reduced'] or event['stop']:events.append((check,event['stop']))
            if event['stop']:break
        self.assertEqual(events,[(5,False),(11,False),(13,True)])
        args.patience=5
        with self.assertRaisesRegex(ValueError,'scheduler-patience'):TrainingControl(optimizer,control_settings(args,True))
    def test_validation_label_policies(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'labelsVal').mkdir();pairs=[{'fixed':'a','moving':'b'}]
            args=SimpleNamespace(root_dir=d,labels_dir='labelsVal',validation_labels='auto')
            self.assertFalse(validation_uses_labels(args,pairs))
            (p/'labelsVal/a').touch()
            with self.assertRaises(ValueError):validation_uses_labels(args,pairs)
            args.validation_labels='no';self.assertFalse(validation_uses_labels(args,pairs))
            args.validation_labels='yes'
            with self.assertRaises(FileNotFoundError):validation_uses_labels(args,pairs)
    @unittest.skipUnless(TORCH,'PyTorch unavailable: actual scheduler integration not run')
    def test_real_scheduler_has_grace_and_restores(self):
        import torch
        def make():
            param=torch.nn.Parameter(torch.tensor(0.))
            return torch.optim.Adam([param],lr=.0003)
        opt=make();c=TrainingControl(opt,settings(scheduler='plateau'))
        for _ in range(3):c.update(.5)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],.00015)
        opt2=make();opt2.load_state_dict(opt.state_dict())
        r=TrainingControl(opt2,settings(scheduler='plateau'),c.state_dict())
        for _ in range(3):self.assertEqual(c.update(.5),r.update(.5))
        self.assertTrue(c.stopped);self.assertGreaterEqual(c.since_lr,2)


class Reporting(unittest.TestCase):
    def test_epoch_report_shared_fields(self):
        from types import SimpleNamespace
        from console_reporting import metric_row,print_epoch_report,selection_status_rows,validation_metric_rows
        c=TrainingControl(SimpleNamespace(param_groups=[{'lr':.0003}]),settings(patience=10))
        c.update(.5);c.update(.4)
        status=selection_status_rows(c,True,False);rows=dict(status)
        self.assertEqual(rows['No improvement'],'1/10 validation checks')
        self.assertEqual(rows['Best validation dice'],'0.500000')
        self.assertEqual(rows['Best checkpoint'],'unchanged')
        self.assertEqual(dict(selection_status_rows(c,False,False))['Best checkpoint'],'not validated this epoch')
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            print_epoch_report(3,40,3e-4,10.,5.,(1.,None),[metric_row('Total loss',.1,.2),*validation_metric_rows({'dice':.7})],status)
        for field in ('Epoch 3/40','validation 5.0s','1.00 / n/a GiB','No improvement','Folded cells (brain)','SDlogJ (brain)','0.700000'):
            self.assertIn(field,stream.getvalue())
    def test_votemorph_and_baselines_print_the_same_epoch_report(self):
        sources=[p for p in (ROOT/'registration_common.py',*ROOT.glob('*/baseline_train.py')) if p.is_file()]
        self.assertTrue(sources)
        for path in sources:
            text=path.read_text()
            for call in ('print_epoch_report(','selection_status_rows(','validation_metric_rows('):self.assertIn(call,text,path)
    def test_environment_has_the_same_keys_everywhere(self):
        from benchmark_core import environment
        env=environment('cpu','float32')
        for key in ('torch','numpy','gpu','gpu_name','torch_version','device','packages'):self.assertIn(key,env)
        self.assertIsNone(env['gpu'])
    def test_inference_scripts_record_the_same_run_fields(self):
        # VoteMorph, learned and conventional baselines must write data_locations (the folders of the evaluated split)
        # and the per-pair timing/compute columns, so their summary and metrics JSON files share one schema.
        sources=[p for p in (ROOT/'inference.py',*ROOT.glob('*/baseline_infer.py'),*ROOT.glob('*/baseline_conventional.py')) if p.is_file()]
        self.assertTrue(sources)
        for path in sources:
            text=path.read_text()
            for field in ('data_locations','timing_scope','inference_seconds','inference_gmacs','parameters_total','peak_cuda_reserved_gib','experiment'):
                self.assertIn(field,text,f'{path}: {field}')
    def test_null_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'x.json';atomic_json(path,{'missing':None,'nan':float('nan'),'inf':float('inf')})
            self.assertEqual(json.loads(path.read_text()),{'missing':None,'nan':None,'inf':None})
    def test_schema_names_and_metrics(self):
        context={'model':{'model':'VoteMorph','variant':'fine-svf'},'labels_available':True,'experiment':{'id':'E11'}}
        flat={'model':'VoteMorph','pairs':2,'dice_mean':.5,'log_jacobian_std_positive_brain_mean':.2}
        name,csv=filenames(context,'VoteMorph');self.assertEqual(name,'VoteMorph-fine-svf-summary.json')
        data=build_summary(flat,context,{},'.',csv)
        self.assertEqual(data['jacobian_and_deformation']['log_jacobian_std_positive_brain_mean'],.2)
        self.assertIsNone(data['computational_complexity']['parameters_total'])
        self.assertIsNone(data['timing']['actual_training_seconds'])
    def test_default_variant(self):
        self.assertEqual(filenames({},'SyN'),('SyN-default-summary.json','SyN-default-cases.csv'))
    def test_progress_tty_does_not_wrap_or_print_each_batch(self):
        class TTY(io.StringIO):
            def isatty(self):return True
        stream=TTY()
        with patch('console_reporting.shutil.get_terminal_size',return_value=__import__('os').terminal_size((30,24))),contextlib.redirect_stdout(stream):
            with BatchProgress('Training',3,1,2,stream=stream) as bar:
                for _ in range(3):bar.update(loss='1.000000')
        lines=stream.getvalue().split('\r')[1:]
        for line in lines:self.assertLessEqual(len(line.replace('\x1b[2K','').rstrip('\n')),28)
    def test_redirected_progress_is_throttled(self):
        stream=io.StringIO();t=[0.]
        with BatchProgress('Testing',5,stream=stream,clock=lambda:t[0]) as bar:
            for _ in range(5):t[0]+=.1;bar.update(Dice=.5)
        self.assertEqual(stream.getvalue().count('ETA'),2)
    def test_print_during_progress_restores_streams(self):
        class TTY(io.StringIO):
            def isatty(self):return True
        stream=TTY()
        with contextlib.redirect_stdout(stream):
            before=sys.stdout
            with BatchProgress('Training',1,stream=stream) as bar:
                print('ordinary message');bar.update()
            self.assertIs(sys.stdout,before)
        self.assertIn('ordinary message',stream.getvalue())


@unittest.skipUnless(NUMPY,'NumPy missing')
class BrainJacobian(unittest.TestCase):
    def test_region_and_positive_filter(self):
        import numpy as np
        from evaluation_metrics import deformation_scores
        j=np.array([1.,math.e,0.,-1.,math.exp(2),1.,1.,1.]).reshape(2,2,2)
        mask=np.zeros_like(j,dtype=bool);mask.flat[:4]=True
        scores=deformation_scores(j,mask)
        self.assertAlmostEqual(scores['nonpositive_jacobian_brain'],.5)
        self.assertAlmostEqual(scores['log_jacobian_std_positive_brain'],.5)
        self.assertNotAlmostEqual(scores['log_jacobian_std_positive'],.5)
    def test_empty_absent_and_no_positive(self):
        import numpy as np
        from evaluation_metrics import deformation_scores
        j=np.ones((2,2,2))
        for mask in (None,np.zeros_like(j,dtype=bool)):
            r=deformation_scores(j,mask);self.assertIsNone(r['log_jacobian_std_positive_brain'])
        r=deformation_scores(-j,np.ones_like(j,dtype=bool));self.assertIsNone(r['log_jacobian_std_positive_brain'])
        self.assertEqual(r['nonpositive_jacobian_brain'],1.)
        with self.assertRaises(ValueError):deformation_scores(j,np.zeros((3,3,3)))
    def test_identity_translation_no_folding(self):
        import numpy as np
        from evaluation_metrics import jacobian_numpy,deformation_scores
        flow=np.zeros((3,5,6,7));flow[0]+=4
        r=deformation_scores(jacobian_numpy(flow),np.ones((5,6,7),bool))
        self.assertAlmostEqual(r['log_jacobian_std_positive_brain'],0.)
        self.assertEqual(r['nonpositive_jacobian'],0.)


@unittest.skipUnless(NUMPY and TORCH,'NumPy and PyTorch are required')
class TorchValidationMetrics(unittest.TestCase):
    """The GPU validation metrics must reproduce the numpy reference metrics."""
    shape=(11,13,9)
    def devices(self):
        import torch
        return ['cpu']+(['cuda'] if torch.cuda.is_available() else [])
    def case(self,seed=0,scale=1.5):
        import numpy as np
        rng=np.random.default_rng(seed)
        flow=(rng.standard_normal((3,*self.shape))*scale).astype(np.float32)
        flow[:,0,0,:]=-0.5;flow[:,1,1,:]=0.5;flow[:,2,2,:]=1.5     # ties: scipy rounds half up
        flow[0,-1]=0.;flow[0,-2]=1.;flow[1,:,0]=-1e-3                 # exactly on and just past the edges
        labels=rng.integers(0,6,self.shape).astype(np.float32)
        mask=rng.random(self.shape)>.4
        return flow,labels,mask
    def close(self,expected,actual):
        self.assertEqual(set(expected),set(actual))
        for key,value in expected.items():
            if value is None or isinstance(value,str):self.assertEqual(value,actual[key],key)
            elif isinstance(value,int):self.assertEqual(value,actual[key],key)
            else:self.assertAlmostEqual(value,actual[key],delta=1e-5*max(1.,abs(value)),msg=key)
    def test_label_warp_matches_scipy(self):
        import numpy as np,torch
        from evaluation_metrics import warp_numpy,warp_labels_torch
        for seed in range(3):
            flow,labels,_=self.case(seed,scale=4.)
            expected=warp_numpy(labels,flow,order=0)
            for device in self.devices():
                actual=warp_labels_torch(torch.from_numpy(labels).to(device),torch.from_numpy(flow).to(device)).cpu().numpy()
                np.testing.assert_array_equal(expected,actual)
    def test_jacobian_and_deformation_scores_match(self):
        import numpy as np,torch
        from evaluation_metrics import jacobian_numpy,jacobian_torch,deformation_scores,deformation_scores_torch
        flow,_,mask=self.case()
        expected_j=jacobian_numpy(flow);expected=deformation_scores(expected_j,mask)
        self.assertGreater(expected['nonpositive_jacobian'],0)       # the case must contain folding
        for device in self.devices():
            j=jacobian_torch(torch.from_numpy(flow).to(device))
            np.testing.assert_allclose(j.cpu().numpy(),expected_j,rtol=1e-5,atol=1e-5)
            self.close(expected,deformation_scores_torch(j,torch.from_numpy(mask).to(device)))
            self.close(deformation_scores(expected_j),deformation_scores_torch(j))
    def test_cell_scores_match(self):
        import torch
        from evaluation_metrics import cell_deformation_scores,cell_deformation_scores_torch
        flow,_,mask=self.case()
        expected=cell_deformation_scores(flow,mask)
        self.assertGreater(expected['cell_fold_fraction'],0)
        for device in self.devices():
            self.close(expected,cell_deformation_scores_torch(torch.from_numpy(flow).to(device),torch.from_numpy(mask).to(device)))
    def test_dice_matches(self):
        import numpy as np,torch
        from evaluation_metrics import dice_scores,dice_scores_torch
        _,a,_=self.case(1);_,b,_=self.case(2);a[a==5]=0                 # label 5 present in one volume only
        mean,per_label=dice_scores(a,b,7)                               # label 6 absent from both: NaN
        for device in self.devices():
            m,p=dice_scores_torch(torch.from_numpy(a).to(device),torch.from_numpy(b).to(device),7)
            self.assertAlmostEqual(mean,m,places=12);np.testing.assert_array_equal(per_label,p)
            with self.assertRaises(ValueError):dice_scores_torch(torch.from_numpy(a+.3).to(device),torch.from_numpy(b).to(device),7)
    def test_validation_scores_same_for_numpy_and_torch_fields(self):
        import numpy as np,torch
        from types import SimpleNamespace
        try:from evaluation import validation_registration_scores
        except ImportError:self.skipTest('evaluation.py is not in this folder')
        flow,labels,mask=self.case()
        native=dict(moving_labels=labels,fixed_labels=np.roll(labels,1,0),fixed_mask=mask)
        dataset=SimpleNamespace(native_pair=lambda index:native,rigid_paths=[None],require_labels=True,
                                preprocessing={'label_ids':list(range(6))},pairs=[{}])
        for cell in (False,True):
            expected=validation_registration_scores(dataset,0,flow,cell)
            for device in self.devices():
                self.close(expected,validation_registration_scores(dataset,0,torch.from_numpy(flow).to(device),cell))


class SourceChecks(unittest.TestCase):
    def test_python_syntax(self):
        for p in ROOT.rglob('*.py'):
            if '__pycache__' not in p.parts:ast.parse(p.read_text())
    def test_optional_dice_argument(self):
        if (ROOT/'votemorph_cli.py').is_file():
            from votemorph_cli import training_parser
            self.assertEqual(training_parser().parse_args(['--dice-weight','0']).lam_dice,0)
            self.assertEqual(training_parser().parse_args(['--no-dice-loss']).lam_dice,0)
        else:
            from baseline_cli import train_parser
            self.assertEqual(train_parser('VoxelMorph').parse_args(['--dice-weight','0']).dice_weight,0)
    def test_experiment_factorial_controls(self):
        if not (ROOT/'experiments.py').is_file():self.skipTest('VoteMorph-specific test')
        from experiments import EXPERIMENTS,configured
        from configuration_data import MODEL_NAMES,ModelConfig
        from experiments import GROUPS
        self.assertEqual(list(EXPERIMENTS),[f'E{i:02d}' for i in range(1,24)])
        self.assertEqual([len(GROUPS[name]) for name in ('core','extension','matching','combined','ablation','all')],[9,3,4,4,3,23])
        base,base_loss=configured('votemorph_coarsetofinest_svf','E01')
        self.assertEqual((base.position_bias,base.head_offsets,base.match_rounds,base.refine_head,base.finest_stage),('mlp','per_head',1,'none',False))
        self.assertEqual((base_loss.lam_aux_sim,base_loss.aux_sim_scale,base_loss.stage_reg_weights),(.25,2,'1,1,1'))
        combined,combined_loss=configured('votemorph_svf','E09')[:2]
        self.assertEqual((combined.match_uncertainty,combined.intra_gnn,combined_loss.lam_inverse),(True,'gated',.01))
        combined=configured('votemorph_svf','E03+E13')[0]
        self.assertEqual((combined.match_uncertainty,combined.match_rounds),(True,2))
        self.assertEqual(configured('votemorph_svf','E14',defaults=dict(feat_ch=32))[0].feat_ch,64)   # a preset replaces a campaign default
        self.assertEqual(configured('votemorph_svf','E14',feat_ch=48,heads=8)[0].feat_ch,48)          # an explicit setting wins
        for model in MODEL_NAMES:
            for key in EXPERIMENTS:
                if key=='E11' and 'coarsetofinest' not in model:
                    with self.assertRaises(ValueError):configured(model,key)   # the stride-1 stage needs the three-stage model
                else:configured(model,key)
        self.assertEqual(configured(MODEL_NAMES[0],'E16')[1].lam_cap,0)
        self.assertEqual(configured('votemorph_coarsetofinest_svf','E11')[0].stage_names,['coarse','fine','finer','finest'])
        self.assertEqual(configured('votemorph_coarsetofinest_svf','E12')[0].stage_names,['coarse','fine','finer','refine'])
        self.assertEqual(configured('votemorph_coarsetofinest_disp','E01',lam_jac=.3)[1].lam_jac,.3)
        self.assertEqual(ModelConfig(model='votemorph_svf').model,'votemorph_svf')
    def test_baselines_follow_published_settings(self):
        if not (ROOT/'run_baselines.py').is_file():self.skipTest('Baseline-specific test')
        import re
        from baseline_cli import infer_parser
        defaults=lambda model:vars(infer_parser(model).parse_args(['--root-dir','/tmp']))
        self.assertEqual({k:defaults('NiftyReg')[k] for k in ('similarity','bending_weight','levels','max_iterations')},
                         dict(similarity='ssd',bending_weight=.0002,levels=3,max_iterations=300))
        syn=defaults('SyN');self.assertEqual((syn['syn_metric'],syn['syn_iterations'],syn['flow_sigma']),('meansquares',[180,80,40],3.))
        lddmm=defaults('LDDMM');self.assertEqual((lddmm['a'],lddmm['p'],lddmm['sigma'],lddmm['sigmaR'],lddmm['niter'],lddmm['intensity_scale']),(5.,2,4.,10.,500,255.))
        deeds=defaults('deedsBCV');self.assertEqual((deeds['grid_spacing'],deeds['search_radius'],deeds['quantisation']),([6,5,4,3,2],[6,5,4,3,2],[5,4,3,2,1]))
        models=(ROOT/'VoxelMorph/models.py').read_text()
        self.assertIn('nb_unet_features=((16, 32, 32, 32), (32, 32, 32, 32, 8, 8))',models[models.index('class VxmDense_1'):models.index('class VxmDense_2')])
        self.assertIn("config['architecture']['window_size'] = [n // 32 for n in config['padded_shape']]",(ROOT/'TransMorph/baseline_train.py').read_text())
        from baseline_cli import train_parser
        self.assertEqual(train_parser('TransMatch').parse_args([]).lr,.0004)   # TransMatch paper and official config: lr 4e-4
        self.assertEqual(train_parser('GMF').parse_args([]).lr,.0001)          # GMF paper, Sec. 4.3: lr 1e-4
        from run_baselines import main as launch
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            launch(['--root-dir','/tmp/fixture','--models','NiftyReg','--phase','test','--dry-run','--niftyreg-flags','--similarity nmi --levels 5'])
        self.assertTrue(re.search(r'infer_NiftyReg.py .*--similarity nmi --levels 5',text.getvalue()))
    def test_baseline_launcher_selection_and_testing(self):
        if not (ROOT/'run_baselines.py').is_file():self.skipTest('Baseline-specific test')
        from run_baselines import main as launch
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            launch(['--root-dir','/tmp/fixture','--models','VoxelMorph','SyN','--test-pairs-json','/tmp/a_test.json','/tmp/b_test.json','--dry-run'])
        lines=text.getvalue().splitlines()
        train=next(l for l in lines if 'train_vxm.py' in l)
        self.assertIn('--patience 10',train);self.assertNotIn('fold',train)
        tests=[l for l in lines if '/infer' in l]
        # Each learned model tests best.pt once per test file; SyN has no checkpoint.
        self.assertEqual(len(tests),4);self.assertTrue(all('--cell-metrics' in l for l in tests))
        self.assertIn('VoxelMorph/testing_a_test ',tests[0]);self.assertIn('training/best.pt',tests[0])
        self.assertIn('VoxelMorph/testing_b_test ',tests[1]);self.assertIn('SyN/testing_b_test ',tests[3])
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            launch(['--root-dir','/tmp/fixture','--models','VoxelMorph','--dry-run'])
        tests=[l for l in text.getvalue().splitlines() if '/infer' in l]
        self.assertEqual(len(tests),1);self.assertIn('VoxelMorph/testing ',tests[0]);self.assertIn('training/best.pt',tests[0])

    def test_launcher_trains_and_tests_best_checkpoint(self):
        from run_baselines import main as launch
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            launch(['--root-dir','/tmp/fixture','--models','UTSRMorph','OTMorph','GroupMorph','ModeTv2-diff-Large','TransMatch','GMF','--dry-run'])
        lines=text.getvalue().splitlines()
        for name,project in (('UTSRMorph','UTSRMorph'),('OTMorph','OTMorph'),('GroupMorph','GroupMorph'),('ModeTv2-diff-Large','ModeTv2'),('TransMatch','TransMatch'),('GMF','GMF')):
            self.assertEqual(sum(f'{project}/train_{name}.py' in l for l in lines),1)
            tests=[l for l in lines if f'{project}/infer_{name}.py' in l]
            self.assertEqual(len(tests),1);self.assertIn(f'{name}/testing ',tests[0]);self.assertIn('training/best.pt',tests[0])
    def test_per_model_published_values(self):
        from run_baselines import main as launch
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            launch(['--root-dir','/tmp/fixture','--models','UTSRMorph','OTMorph','GroupMorph','--phase','train','--dry-run','--smooth-weight','0.3',
                    '--model-lr','UTSRMorph=0.0002','--model-smooth-weight','OTMorph=2'])
        train={l.split(']')[0][1:]:l for l in text.getvalue().splitlines() if l.startswith('[')}
        self.assertTrue(train['UTSRMorph'].endswith('--lr 0.0002') or '--lr 0.0002 ' in train['UTSRMorph'])
        self.assertIn('--smooth-weight 0.3 --smooth-weight 2.0',train['OTMorph'])   # the later flag wins
        self.assertNotIn('--lr ',train['GroupMorph']+' ');self.assertNotIn('--smooth-weight 2.0',train['GroupMorph'])
        with self.assertRaises(ValueError),contextlib.redirect_stdout(io.StringIO()):
            launch(['--root-dir','/tmp/fixture','--models','OTMorph','--dry-run','--model-lr','NoSuchModel=1'])
    @unittest.skipUnless(TORCH,'needs torch')
    def test_modetv2_operator_matches_the_cuda_kernel_indexing(self):
        import torch
        spec=importlib.util.spec_from_file_location('modet_functional',ROOT/'ModeTv2/network/functional.py')
        functional=importlib.util.module_from_spec(spec);spec.loader.exec_module(functional)
        torch.manual_seed(0)
        q=torch.randn(1,2,3,4,2,5,dtype=torch.float64);k=torch.randn(1,2,5,6,4,5,dtype=torch.float64);rpb=torch.randn(2,3,3,3,dtype=torch.float64)
        out=functional.modet_torch(q,k,rpb)
        for y in range(27):   # modet_fw_kernel: y = (ki*3 + kj)*3 + kk, key at (i+ki, j+kj, k+kk)
            a,b,c=y//9,(y//3)%3,y%3
            expected=(q*k[:,:,a:a+3,b:b+4,c:c+2]).sum(-1)+rpb[:,a,b,c].view(1,-1,1,1,1)
            self.assertTrue(torch.allclose(out[...,y],expected))
    @unittest.skipUnless(TORCH,'needs torch')
    def test_one_training_step_on_cpu(self):
        import subprocess
        script=("import sys,torch;sys.path.insert(0,'.');from baseline_cli import train_parser;from baseline_runtime import model_settings,make_model,make_optimizer,training_terms,predict;"
                "name=sys.argv[1];s=[64,64,64];a=train_parser(name).parse_args(['--ot-steps','1'] if name=='OTMorph' else []);"
                "c=dict(model=name.split('-')[0],variant=name,native_shape=[60,62,64],padded_shape=s,lr=a.lr,smooth_weight=1.,dice_weight=1.,sim_loss='lncc',sim_weight=1.,"
                "sim_alpha=.5,lncc_window=9,dice_chunk_size=4,label_ids=[0,1,2]);c.update(model_settings(name,a));"
                "c.get('architecture',{}).update(window_size=[2,2,2]) if 'architecture' in c else None;"
                "m=make_model(c,'cpu');o=make_optimizer(m,c);x,y=torch.rand(1,1,60,62,64),torch.rand(1,1,60,62,64);l=lambda:torch.randint(0,3,(1,1,60,62,64));"
                "t=training_terms(m,x,y,dict(moving_labels=l(),fixed_labels=l()),c);t['loss'].backward();o.step();m.eval();"
                "w,f=predict(m,x,y,c);assert torch.isfinite(t['loss']) and w.shape==(1,1,60,62,64) and f.shape==(1,3,60,62,64);"
                # the network's own warp must equal the framework's warp of its field (same displacement convention)
                "from baseline_runtime import warp_tensor;from registration_common import pad;xp,yp=pad(x,s),pad(y,s);"
                "ow,of=m(xp,yp);d=(ow-warp_tensor(xp,of))[...,2:-2,2:-2,2:-2].abs().max();assert d<1e-5,float(d);print('ok')")
        for project,name in (('UTSRMorph','UTSRMorph-Small'),('OTMorph','OTMorph'),('GroupMorph','GroupMorph'),('ModeTv2','ModeTv2-diff'),('TransMatch','TransMatch'),('GMF','GMF')):
            result=subprocess.run([sys.executable,'-c',script,name],cwd=ROOT/project,capture_output=True,text=True)
            self.assertEqual(result.stdout.strip().splitlines()[-1:],['ok'],f'{name}: {result.stderr[-2000:]}')
    @unittest.skipUnless(TORCH,'needs torch')
    def test_gmf_follows_the_paper(self):
        """GMF is written from the paper (no official code): Eq. (4) fusion weights and Eq. (10) field fusion."""
        import subprocess
        script=("import sys,torch;sys.path.insert(0,'.');from network.gmf import TMAF,GMF,warp,channel_shuffle;torch.manual_seed(0);"
                "t=TMAF(8);a,b=torch.rand(1,8,6,6,6),torch.rand(1,8,6,6,6);"
                # zero convolutions give uniform softmax weights: W = 1/2 + 1/2 + 1 = 2 for both inputs (Eq. 4)
                "[torch.nn.init.zeros_(p) for p in t.parameters()];assert torch.allclose(t(a,b),2*a+2*b);"
                "x=torch.arange(8.).view(1,8,1,1,1);assert channel_shuffle(x,4).flatten().tolist()==[0,2,4,6,1,3,5,7];"
                "m=GMF(channels=1,levels=3).eval();f=torch.zeros(1,3,8,8,8);u=0.1*torch.randn(1,3,8,8,8);"
                # Eq. (10): phi_s = phi_{s-1} o varphi_s + varphi_s, with warp(phi, varphi) as the composition
                "assert torch.allclose(warp(f,u)+u,u);print('ok')")
        result=subprocess.run([sys.executable,'-c',script],cwd=ROOT/'GMF',capture_output=True,text=True)
        self.assertEqual(result.stdout.strip().splitlines()[-1:],['ok'],result.stderr[-2000:])


class AbsentLabels(unittest.TestCase):
    def test_skip_rule_leaves_out_labels_absent_from_either_input(self):
        import numpy as np
        from evaluation_metrics import absent_label_rule,skipped_labels,dice_scores,surface_scores
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(absent_label_rule(folder),'score')                  # no manifest: score every label
            (Path(folder)/'dataset.json').write_text(json.dumps({'absent_labels':'skip'}))
            self.assertEqual(absent_label_rule(folder),'skip')
        moving=np.zeros((8,8,8),int);fixed=np.zeros((8,8,8),int)
        moving[1:4,1:4,1:4]=1;fixed[1:4,1:4,2:5]=1;fixed[5:7,5:7,5:7]=2       # label 2 only in the fixed image
        warped=moving.copy()
        self.assertIsNone(skipped_labels(moving,fixed,3,'score'))
        skip=skipped_labels(moving,fixed,3,'skip')
        self.assertEqual(skip.tolist(),[False,False,True])
        scored,_=dice_scores(warped,fixed,3);skipped,per_label=dice_scores(warped,fixed,3,skip)
        self.assertAlmostEqual(scored,(2/3+0)/2);self.assertAlmostEqual(skipped,2/3);self.assertTrue(np.isnan(per_label[1]))
        self.assertEqual(surface_scores(warped,fixed,[0,1,2],(1,1,1))['hd95_label_2'],'+inf')
        result=surface_scores(warped,fixed,[0,1,2],(1,1,1),skip)
        self.assertIsNone(result['hd95_label_2']);self.assertEqual(result['surface_labels_skipped'],1)
        lost=np.zeros_like(moving)                                              # a label lost by the warp is still scored
        self.assertEqual(dice_scores(lost,fixed,3,skip)[0],0.0)


class DeedsAffine(unittest.TestCase):
    def test_ants_transform_equals_the_deeds_convention(self):
        try:
            import ants
        except ImportError:
            self.skipTest('antspyx not installed')
        import numpy as np
        from scipy.ndimage import map_coordinates
        folder=ROOT if (ROOT/'deeds_affine.py').is_file() else ROOT/'VoxelMorph'   # Baseline_Comparison keeps the data code per model
        if str(folder) not in sys.path:sys.path.insert(0,str(folder))
        from deeds_affine import write_transform,matrix_path
        from registration_data import as_ants
        import nibabel as nib
        rng=np.random.default_rng(0);shape=(24,20,22)
        labels=np.zeros(shape,np.float32);labels[5:15,4:14,6:16]=1;labels[14:20,10:17,3:9]=2
        affine=np.diag([2.,2.,2.,1.]);affine[:3,3]=(-20,5,30)
        reference=nib.Nifti1Image(labels,affine)
        written=np.eye(4);written[:3,:3]+=rng.normal(0,.05,(3,3));written[3,:3]=(1.5,-2.,.75)   # linearBCV layout: translation in the last row
        x=written.T;idx=np.indices(shape).reshape(3,-1).astype(float);coords=x[:3,:3]@idx+x[:3,3:4]
        inside=np.all([(coords[k]>=0)&(coords[k]<=shape[k]-1) for k in range(3)],0).reshape(shape)
        direct=map_coordinates(labels,coords,order=0,mode='nearest').reshape(shape)
        with tempfile.TemporaryDirectory() as folder:
            write_transform(written,affine,affine,Path(folder)/'a.mat')
            warped=ants.apply_transforms(fixed=as_ants(labels,reference),moving=as_ants(labels,reference),
                                         transformlist=[str(Path(folder)/'a.mat')],interpolator='nearestNeighbor').numpy()
        self.assertGreater((warped[inside]==direct[inside]).mean(),.999)
        self.assertEqual(matrix_path('/r',{'fixed':'F_0000.nii.gz','moving':'M_0001.nii.gz'}).name,'M_0001__to__F_0000.txt')


if __name__=='__main__':unittest.main()
