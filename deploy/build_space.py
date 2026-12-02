"""Put the app on a Hugging Face Space, so it has a public web address.

Work 2 planned this ("Sharing the demo: Hugging Face Spaces") and we never
did it. A public address means anyone can try the app without installing
anything, and on demo day nothing depends on one laptop.

The Space needs much less than the repo: no model (the product vectors are
precomputed in data/app_index.npz), no PyTorch, no raw data. This copies
just what the app reads into deploy/space_build/, and with --upload sends
it to the Space.

    python deploy/build_space.py                                  # assemble only
    python deploy/build_space.py --upload helenacollart/same-thing-for-less

The upload asks for a Hugging Face write token. Type it into the prompt,
never into a chat or a file.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / 'deploy' / 'space_build'
TEMPLATE = ROOT / 'deploy' / 'space'

FILES = [
    'app/app.py', 'app/look.py',
    'src/build_index.py', 'src/off_benchmark.py', 'src/scoring.py',
    'src/similarity.py', 'src/textprep.py',
    'data/products.parquet', 'data/app_index.npz', 'data/ecoscore_estimates.csv',
    '.streamlit/config.toml',
]


def assemble():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    for name in FILES:
        target = BUILD / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for item in TEMPLATE.iterdir():
        shutil.copy2(item, BUILD / item.name)
    size = sum(f.stat().st_size for f in BUILD.rglob('*') if f.is_file()) / 1e6
    print(f'Assembled {len(list(BUILD.rglob("*.*")))} files, {size:.0f} MB, in {BUILD}')


def upload(repo_id):
    from getpass import getpass

    from huggingface_hub import HfApi, get_token
    # A token from `huggingface_hub.login()` or HF_TOKEN is used if there is
    # one; otherwise it is asked for here, where it is not echoed or saved.
    api = HfApi(token=get_token() or getpass('Hugging Face write token: '))
    api.create_repo(repo_id, repo_type='space', space_sdk='docker', exist_ok=True)
    api.upload_folder(folder_path=str(BUILD), repo_id=repo_id, repo_type='space',
                      commit_message='Update the app from the GitHub repo')
    print(f'Done. It builds in a few minutes at https://huggingface.co/spaces/{repo_id}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upload', metavar='USER/SPACE', default=None)
    args = parser.parse_args()
    assemble()
    if args.upload:
        upload(args.upload)


if __name__ == '__main__':
    main()
