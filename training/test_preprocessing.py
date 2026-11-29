import tempfile
from pathlib import Path
import json
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

from prepare_dataset import prepare
from train_lora import ShadowDataset


class TestPreprocessing(unittest.TestCase):
    def test_preprocessing_and_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); raw=root/'raw'; raw.mkdir()
            dirs=['shadowfree_imgs','shadow_imgs','object_masks','shadow_masks']
            for d in dirs: (raw/d).mkdir()
            for i in range(14):
                source=Image.new('RGB',(128,128),(205-i,195,180))
                obj=Image.new('L',(128,128)); ImageDraw.Draw(obj).rectangle((30,35,80,80),fill=255)
                shadow=Image.new('L',(128,128)); ImageDraw.Draw(shadow).ellipse((25,78,101,95),fill=255)
                source.paste((80,70,60),(0,0,128,128),obj)
                target=source.copy(); target.paste((110,100,90),(0,0,128,128),shadow); target.paste(source,(0,0),obj)
                for d,im in zip(dirs,[source,target,obj,shadow]): im.save(raw/d/f'{i}.png')
            (raw/'train.txt').write_text('\n'.join(map(str,range(12))))
            (raw/'test.txt').write_text('12\n13\n')
            out=root/'prepared'
            subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_dataset.py')),'--raw',str(raw),'--output',str(out),
                            '--size','128','--max-train','5','--max-val','1','--max-test','2'],check=True)
            groups=[]
            for split in ('train','val','test'):
                rows=[json.loads(x) for x in (out/f'{split}.jsonl').read_text().splitlines()]; groups.append({r['group'] for r in rows})
                ds=ShadowDataset(out,split); b=ds[0]; self.assertEqual(tuple(b['source'].shape),(3,128,128)); self.assertEqual(tuple(b['mask'].shape),(1,128,128))
                r=rows[0]; m=np.asarray(Image.open(out/r['mask']))>0; o=np.asarray(Image.open(out/r['object_mask']))>0; s=np.asarray(Image.open(out/r['shadow_mask']))>0
                self.assertFalse(np.any(m&o)); self.assertTrue(np.all(m[s])); self.assertTrue(m.any())
            self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])


if __name__=='__main__': unittest.main()
