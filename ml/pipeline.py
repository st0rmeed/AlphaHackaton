import subprocess

for step in ['clean', 'generate', 'train', 'evaluation']:
    print(f'\n\n__________ началось выполнение {step}.ipynb __________\n\n')
    subprocess.run(
        f'jupyter nbconvert --to notebook --execute --inplace notebooks/{step}.ipynb',
        shell=True,
        check=True,
    )