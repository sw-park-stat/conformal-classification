"""Quick check from the repository root. Run with python -m src.demo."""

from .experiment import draw_trial, evaluate


def main():
    trial = draw_trial(run=0)
    results = evaluate(trial, k=5)
    for name, (discrete, integrated) in results.items():
        print(name)
        print("First test row, labels 1–4")
        print("  One draw          ", discrete[0].astype(int))
        print("  Inclusion chances ", integrated[0].round(4))
        print("  Expected size     ", round(integrated[0].sum(), 4))


if __name__ == "__main__":
    main()
