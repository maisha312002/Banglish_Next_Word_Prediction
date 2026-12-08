r"""Banglish Keys: publish the app online, free and permanent, as a Hugging Face *static* Space.

The model runs inside each visitor's browser (ONNX Runtime Web), so no paid server is needed.
Needs: a free Hugging Face account and a "Write" access token (huggingface.co -> Settings -> Access Tokens).

    python publish_to_hf.py                 (uses the folder web/ made by export_web.py)
    python publish_to_hf.py --name banglish-keys
"""
import argparse
import getpass
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="banglish-keys", help="name of the Space (part of the link)")
    ap.add_argument("--web", default=os.path.join(HERE, "web"))
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.web, "model.onnx")):
        sys.exit("The browser version is missing. Run:  python export_web.py")
    size_mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.web) for f in fs) / 1e6
    print(f"Uploading {size_mb:.0f} MB from {a.web}")

    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or getpass.getpass("Paste your Hugging Face WRITE token (it stays hidden) and press Enter: ").strip()
    api = HfApi(token=token)
    try:
        user = api.whoami()["name"]
    except Exception as e:
        sys.exit(f"The token did not work ({e}). Create a token with 'Write' access and try again.")
    repo_id = f"{user}/{a.name}"
    print(f"Creating the Space {repo_id} (static, free) ...")
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    print("Uploading (a few minutes for the ~90 MB model) ...")
    api.upload_folder(folder_path=a.web, repo_id=repo_id, repo_type="space", commit_message="Upload Banglish Keys")
    print("\n" + "=" * 72)
    print(" Done! Open the link below; the first visit downloads the model once (~90 MB),")
    print(" after that the browser keeps it.")
    print(f" Link to share:   https://huggingface.co/spaces/{repo_id}")
    print(f" Full-page link:  https://{user.lower()}-{a.name.lower()}.static.hf.space")
    print("=" * 72)


if __name__ == "__main__":
    main()
