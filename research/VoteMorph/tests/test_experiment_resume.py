import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from run_experiments import main
from training_control import select_checkpoint,prepare_fresh_directory

class ExperimentResumeTests(unittest.TestCase):
    def test_dry_run_has_no_side_effects_and_propagates_controls(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'results';text=io.StringIO()
            with contextlib.redirect_stdout(text):
                main(['--root-dir',d,'--output-root',str(out),'--models','fine','--experiments','E01','--dice-weight','0','--dry-run'])
            self.assertFalse(out.exists())
            self.assertEqual(text.getvalue().count('--resume auto'),2)
            self.assertIn('--lam-dice 0.0',text.getvalue());self.assertIn('--scheduler-patience 3',text.getvalue())
    def test_original_and_new_experiment_selection(self):
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(['--root-dir','/tmp/fixture','--experiments','E16,E22','--models','votemorph_svf','--phase','train','--dry-run'])
        self.assertEqual(text.getvalue().count('--resume auto'),2)
        self.assertIn('--cross-connectivity dense',text.getvalue());self.assertIn('--lam-aux-sim 0.0',text.getvalue())
    def test_groups_combinations_and_new_options(self):
        base=['--root-dir','/tmp/fixture','--models','votemorph_coarsetofinest_svf','--phase','train','--dry-run']
        def run(*flags):
            text=io.StringIO()
            with contextlib.redirect_stdout(text):main(base+list(flags))
            return text.getvalue()
        self.assertEqual(run('--experiments','core').count('--resume auto'),9)
        self.assertEqual(run('--experiments','all').count('--resume auto'),23)
        self.assertEqual(run().count('--resume auto'),9)                     # the default group is core
        e01=run('--experiments','E01')
        for flag in ('--position-bias mlp','--head-offsets per_head','--lam-aux-sim 0.25','--stage-reg-weights 1,1,1','--query-chunk 32768'):
            self.assertIn(flag,e01)
        combined=run('--experiments','E04+E13')
        self.assertIn('--intra-gnn gated',combined);self.assertIn('--match-rounds 2',combined);self.assertIn('/E04-E13_gated_gnn_two_rounds_',combined)
        wide=run('--experiments','E14')
        self.assertIn('--feat-ch 64',wide);self.assertIn('--heads 8',wide);self.assertIn('--head-hidden 128',wide)
        self.assertIn('--refine-head cnn',run('--experiments','E12'));self.assertIn('--finer-interpolator linear',run('--experiments','E10'))
        self.assertIn('--finest-stage',run('--experiments','E11'))
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(['--root-dir','/tmp/fixture','--models','votemorph_svf','--experiments','E11','--dry-run'])
        self.assertIn('skipped',text.getvalue());self.assertNotIn('--resume auto',text.getvalue())
        folder=lambda text:next(l for l in text.splitlines() if l.startswith('Training: '))
        # Compute-only settings keep the run folder; augmentation and a scientific setting change it.
        self.assertEqual(folder(e01),folder(run('--experiments','E01','--query-chunk','4096','--no-attention-checkpoint')))
        augmented=run('--experiments','E01','--augment')
        self.assertIn('--augment --augment-strength 1.0',augmented);self.assertNotEqual(folder(e01),folder(augmented))
        self.assertNotEqual(folder(e01),folder(run('--experiments','E01','--stage-reg-weights','1,1,0.3')))
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(['--root-dir','/tmp/fixture','--models','votemorph_svf','--experiments','E01','--phase','test','--symmetric','--dry-run'])
        self.assertIn('--symmetric',text.getvalue());self.assertIn('testing_test_symmetric',text.getvalue())
        text=io.StringIO()   # displacement models have no exact inverse: tested the standard way
        with contextlib.redirect_stdout(text):main(['--root-dir','/tmp/fixture','--models','votemorph_disp','--experiments','E01','--phase','test','--symmetric','--dry-run'])
        self.assertNotIn('--symmetric',text.getvalue());self.assertNotIn('_symmetric',text.getvalue())
        for bad in ('E99','E01+E01','E01+E99','E03-04'):
            with self.assertRaises(ValueError),contextlib.redirect_stdout(io.StringIO()):main(base+['--experiments',bad])
    def test_jac_weight_scales_experiment_values_and_clashes_are_refused(self):
        base=['--root-dir','/tmp/fixture','--models','votemorph_coarsetofinest_disp','--phase','train','--dry-run']
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(base+['--experiments','E01,E04','--jac-weight','0.05'])
        self.assertEqual([float(l.split('--lam-jac ')[1].split()[0]) for l in text.getvalue().splitlines() if '--lam-jac ' in l],[.05,.05])
        for flags,message in ((['--experiments','E22','--lam-aux-sim','0.1'],'lam_aux_sim'),(['--experiments','E14','--feat-ch','48'],'feat_ch'),
                              (['--experiments','E06','--lam-inverse','0.1'],'--inverse-weight'),(['--experiments','E01','--lam-jac','0.05','--jac-weight','0.05'],'not both')):
            with self.assertRaisesRegex(ValueError,message),contextlib.redirect_stdout(io.StringIO()):main(base+flags)
        with contextlib.redirect_stdout(io.StringIO()):main(base+['--experiments','E01,E05','--lam-jac','0.05','--norm','group'])
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(base+['--experiments','E06','--inverse-weight','0.05'])
        self.assertIn('--lam-inverse 0.05',text.getvalue())
    def test_best_checkpoint_and_several_test_files(self):
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            main(['--root-dir','/tmp/fixture','--experiments','E01','--models','votemorph_svf','--phase','test','--dry-run',
                  '--test-pairs-json','/tmp/fixture/unpaired_test.json','/tmp/fixture/paired_test.json'])
        lines=[l for l in text.getvalue().splitlines() if 'infer_votemorph_svf.py' in l]
        self.assertEqual(len(lines),2);self.assertTrue(all('/training/best.pt' in l for l in lines))
        self.assertIn('testing_test_unpaired_test ',lines[0]);self.assertIn('testing_test_paired_test ',lines[1])
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            main(['--root-dir','/tmp/fixture','--experiments','E01','--models','votemorph_svf','--phase','test','--dry-run'])
        lines=[l for l in text.getvalue().splitlines() if 'infer_votemorph_svf.py' in l]
        self.assertEqual(len(lines),1);self.assertIn('/training/best.pt',lines[0]);self.assertIn('testing_test ',lines[0])
        text=io.StringIO()
        with contextlib.redirect_stdout(text):main(['--root-dir','/tmp/fixture','--experiments','E01','--models','votemorph_svf','--phase','train','--dry-run'])
        self.assertIn('--patience 10',text.getvalue())
    def test_requested_checkpoint_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'best.pt').touch()
            self.assertEqual(select_checkpoint(root),root/'best.pt')
            (root/'last.pt').touch();self.assertEqual(select_checkpoint(root),root/'last.pt')
            with self.assertRaises(FileExistsError):select_checkpoint(root,None)
    def test_checkpoint_free_restart_preserves_previous_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'config.json').write_text('{"old":true}')
            self.assertIsNone(select_checkpoint(root))
            prepare_fresh_directory(root)
            self.assertEqual(next((root/'previous_attempts').rglob('config.json')).read_text(),'{"old":true}')
if __name__=='__main__':unittest.main()
