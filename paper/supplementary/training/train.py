"""DIRP training entry point for anonymous review."""
import runpy

if __name__ == "__main__":
    runpy.run_module("train_single_stop_sign", run_name="__main__")
