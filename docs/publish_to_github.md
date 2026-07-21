# Publish to GitHub

The local repository is ready to publish as `Echo-eye`.

Do not put a GitHub password in a command line, config file, script, or remote URL. Use browser login, GitHub CLI authentication, or a personal access token.

## Option 1: GitHub CLI

Install GitHub CLI, then run:

```powershell
gh auth login
cd D:\breastdata\Echo-eye
gh repo create wyhhxx1121/Echo-eye --public --source . --remote origin --push
```

If the repository has already been created on GitHub:

```powershell
cd D:\breastdata\Echo-eye
git remote add origin https://github.com/wyhhxx1121/Echo-eye.git
git push -u origin main
```

## Option 2: GitHub web upload

1. Create a public repository named `Echo-eye` under `wyhhxx1121`.
2. Upload the files from `D:\breastdata\Echo-eye`.
3. Do not upload local `data/`, `runs/`, `weights/`, checkpoints, or manuscript `.docx` files.

The `.gitignore` file is configured to exclude private data, generated outputs, model weights, and manuscript files.
