import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'data/training/raw/desobav2'


def locate(root):
    for f in sorted(root.rglob('train.txt')):
        if all((f.parent / d).is_dir() for d in ('shadowfree_imgs', 'shadow_imgs', 'object_masks', 'shadow_masks')):
            return f.parent
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--archive', type=Path, help='RAR descargado desde la fuente oficial; evita usar el mirror')
    p.add_argument('--full-resolution', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if (found := locate(a.output)):
        print('Dataset ya extraído:', found)
        return
    if a.archive:
        archive = a.archive.resolve()
    else:
        from huggingface_hub import hf_hub_download
        filename = 'hr.rar' if a.full_resolution else 'desobav2.rar'
        archive = Path(hf_hub_download(repo_id='imthanhlv/DESOBAv2', repo_type='dataset', filename=filename,
                                       local_dir=a.output.parent / 'archives'))
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if shutil.which('unrar'):
        cmd = ['unrar', 'x', '-o+', str(archive), str(a.output.resolve()) + '/']
    elif shutil.which('7z'):
        cmd = ['7z', 'x', '-y', str(archive), '-o' + str(a.output.resolve())]
    else:
        raise RuntimeError('Instala unrar o 7z (en Colab: apt-get install -y unrar).')
    subprocess.run(cmd, check=True)
    found = locate(a.output)
    if not found:
        raise RuntimeError('No se encontró la estructura DESOBAv2. Revisa el contenido extraído.')
    print('Dataset extraído:', found)


if __name__ == '__main__':
    main()
