"""Add a ``resenc-pocket`` masked-autoencoder model to an installed MISFIT.

ONLY NEEDED FOR MISFIT 0.2.0-alpha. MISFIT 0.3.0-alpha (2026-11-19) and later
have ``resenc-pocket`` built in; on those this script finds it already
registered and changes nothing. 00_setup_env.sh runs it only when needed.

MISFIT 0.2.0-alpha pretrains MIST's full ResEnc (channels double, ~102M
parameters). MIST 3.0 also has ``resenc-pocket`` (32 channels in every stage,
same stages and blocks). This script makes MISFIT able to pretrain it, so the
encoder transfers straight into ``mist_train --model resenc-pocket``.

It edits two files of the installed package and stops with an error, changing
nothing, if they don't look exactly as expected (e.g. after a MISFIT upgrade).

    python add_misfit_resenc_pocket.py
"""

from pathlib import Path

import misfit

PKG = Path(misfit.__file__).resolve().parent
MAE = PKG / "models" / "resenc" / "misfit_resenc_mae.py"
REG = PKG / "models" / "resenc" / "resenc_registry.py"

EDITS = [
    (MAE,
     "        target_spacing: tuple[float, float, float] | None = None,\n"
     "        **kwargs: Any,\n",
     "        target_spacing: tuple[float, float, float] | None = None,\n"
     "        use_pocket_model: bool = False,\n"
     "        **kwargs: Any,\n"),
    (MAE,
     "            use_deep_supervision=False,\n        )\n",
     "            use_deep_supervision=False,\n"
     "            use_pocket_model=use_pocket_model,\n        )\n"),
]

REGISTRY_ADDITION = '''

@register_model("resenc-pocket")
def _resencmae_pocket(**kwargs) -> ResEncMAE:
    """ResEnc UNet with 32 filters in every stage (MIST's resenc-pocket), MAE objective."""
    return ResEncMAE(use_pocket_model=True, **kwargs)
'''


def main() -> None:
    texts = {MAE: MAE.read_text(encoding="utf-8"), REG: REG.read_text(encoding="utf-8")}
    if '"resenc-pocket"' in texts[REG]:
        print("resenc-pocket is already registered; nothing to do.")
        return
    for path, old, new in EDITS:
        if texts[path].count(old) != 1:
            raise SystemExit(f"Unexpected contents in {path}; MISFIT version changed? No edits made.")
        texts[path] = texts[path].replace(old, new)
    texts[REG] = texts[REG].rstrip("\n") + "\n" + REGISTRY_ADDITION
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
    print(f"Added resenc-pocket to MISFIT at {PKG}")


if __name__ == "__main__":
    main()
