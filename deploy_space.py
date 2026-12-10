"""Create a private Docker Space from the files used by Aiayn at runtime."""
import shutil
import tempfile
from getpass import getpass
from pathlib import Path

from huggingface_hub import HfApi, get_token
from requests.exceptions import HTTPError

ROOT = Path(__file__).resolve().parent
FILES = (
    "Dockerfile", "requirements.txt", "requirements-vision.txt", "decoder.py",
    "english_chat.py", "app.py", "rag.py", "chat.html", "documents.html", "vision.py", "vision.html", "workspace.css",
    "prepare_vision.py", "runs/english/best.pt", "runs/english/tokenizer.model", "runs/english/prompts.json",
)


def stage(folder):
    for name in FILES:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    metadata = "---\ntitle: Aiayn\nsdk: docker\napp_port: 8000\n---\n\n"
    (folder / "README.md").write_text(
        metadata + (ROOT / "README.md").read_text(encoding="utf8"), encoding="utf8"
    )


def authenticated_account():
    token = get_token()
    if token:
        api = HfApi(token=token)
        try:
            return api, api.whoami()["name"]
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code != 401:
                raise
            print("Hugging Face rejected the saved token.")
    token = getpass("Paste a Hugging Face write token for this deployment (hidden): ").strip()
    if not token:
        raise SystemExit("A token is required to deploy.")
    api = HfApi(token=token)
    try:
        return api, api.whoami()["name"]
    except HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 401:
            raise SystemExit("Hugging Face rejected this token. Create a new token and retry.") from None
        raise


def main():
    api, username = authenticated_account()
    repo = f"{username}/aiayn"
    with tempfile.TemporaryDirectory() as temp:
        stage(Path(temp))
        if api.repo_exists(repo, repo_type="space"):
            files = api.list_repo_files(repo, repo_type="space")
            if ".aiayn-deployment" not in files:
                raise SystemExit(f"The Space {repo} already exists. Choose a new Space name.")
        else:
            try:
                api.create_repo(repo, repo_type="space", private=True, space_sdk="docker")
            except HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 402:
                    reason = exc.response.text.strip()
                    raise SystemExit(f"Hugging Face requires payment to create {repo}.\n{reason}") from None
                if exc.response is None or exc.response.status_code != 403:
                    raise
                raise SystemExit(
                    f"Signed in as {username}, but Hugging Face denied creation of {repo}. "
                    "Use an access token with Write permission in this personal namespace."
                ) from None
        (Path(temp) / ".aiayn-deployment").write_text("Aiayn Docker deployment\n")
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=temp,
                          commit_message="Deploy Aiayn chat, document QA and image recognition")
    print(f"Uploaded. Follow the build and open the app at https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
