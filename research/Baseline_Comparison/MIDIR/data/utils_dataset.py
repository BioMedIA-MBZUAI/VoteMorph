import os, sys, json
from typing import List, Tuple, Dict, Optional
from pathlib import Path

PairDict = Dict[str, str]

def make_pair_dicts(root_dir: Path | str, images_dir: str = "imagesTr", masks_dir: str = "masksTr", labels_dir: str = "labelsTr") -> List[PairDict]:
        root = Path(root_dir)
        img_dir = root / images_dir
        msk_dir = root / masks_dir
        lbl_dir = root / labels_dir

        def list_files(d: Path) -> Dict[str,str]:
            out = {}
            for p in sorted(d.iterdir()):
                if p.suffix in (".gz", ".nii"):
                    stem = p.name.replace(".nii.gz", "").replace(".nii", "")
                    out[stem] = p.name
            return out

        imgs = list_files(img_dir)
        msks = list_files(msk_dir)
        lbls = list_files(lbl_dir)


        cases = sorted([k for k in imgs.keys() if k in msks and k in lbls])
        pairs: List[PairDict] = []
        for i in range(len(cases)-1):
            fixed = cases[i]
            moving = cases[i+1]
            pairs.append({
            "fixed": imgs[fixed],            
            "moving": imgs[moving],            
            })
        return pairs

class ANY_Dataset:
    def __init__(self, OASIS_dir, OASIS_DESC):        
        with open(os.path.join(OASIS_dir, OASIS_DESC), "r") as f:
            oasis_dataset = json.load(f)
        self.training_cases = self.extract_training_cases(oasis_dataset['training'])
        self.testing_cases = self.extract_training_cases(oasis_dataset['test'])

        self.traning_pairs_all = self.generate_training_pairs_1(self.training_cases)        
        self.validation_pairs = [{'fixed': os.path.basename(pair['fixed']), 'moving': os.path.basename(pair['moving'])} for pair in oasis_dataset['registration_val']]
        self.testing_pairs = [{'fixed': os.path.basename(pair['fixed']), 'moving': os.path.basename(pair['moving'])} for pair in oasis_dataset['registration_test']] 

    def extract_training_cases(self, training_validation_cases, validation_start_filename='OASIS_0395_0000.nii.gz'):
        training_cases = []
        for case in training_validation_cases:                        
                if os.path.basename(case['image'])==validation_start_filename:
                        break
                training_cases.append(case)
        return training_cases
    
    def generate_training_pairs_1(self, training_cases):
        training_pairs = []
        for i in range(len(training_cases)-1):
            fixed = training_cases[i]        
            moving = training_cases[i+1]
            training_pairs.append({
            "fixed": os.path.basename(fixed['image']),            
            "moving": os.path.basename(moving['image'])})
        return training_pairs
    
    def get_training_pairs_ratio(self, ratio=0.5):
         return self.traning_pairs_all[:int(len(self.traning_pairs_all)*ratio)]