"""Download the same seven POS taggers into the separate outcome model store.

Run with .venv-outcomes/bin/python -m outcome_prediction.download_models.
This downloads resources; it does not open the POS final test or fit a forest.
"""

import argparse

from .runtime import configure_runtime


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Existing downloader names, or punkt")
    args = parser.parse_args(argv)
    model_dir = configure_runtime()
    from scotus_pos import download_models

    download_models._use_system_certificates()
    model_dir.mkdir(exist_ok=True)
    names = args.models or ["punkt", *download_models.STEPS]
    for name in names:
        print(f"Downloading {name} into {model_dir}", flush=True)
        if name == "punkt":
            import nltk

            if not nltk.download("punkt_tab", download_dir=str(model_dir / "nltk_data"), quiet=True):
                raise RuntimeError("Could not download English sentence-tokenizer resources")
        else:
            download_models.STEPS[name]()
        print(f"Ready: {name}", flush=True)


if __name__ == "__main__":
    main()
