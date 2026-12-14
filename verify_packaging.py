"""Execute the notebook's real download cell with local fixtures and a download stub."""

import contextlib
import ast
import io
import json
import os
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Kaggle_七算子与模型.ipynb"
SOURCE_FILES = ("reference.py", "kernels.py", "experiment.py", "tuning.py",
                "expanded_reference.py", "expanded_kernels.py", "expanded_ops.py",
                "expanded_suite.py", "prepare_text.py", "lm_training.py",
                "expanded_plots.py", "verify_expanded.py")


class PackagingTests(unittest.TestCase):
    def check_packaging(self, absolute_run, change_directory):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        package_cell = next("".join(cell["source"]) for cell in notebook["cells"]
                            if cell["cell_type"] == "code" and "def package_results" in "".join(cell["source"]))
        package_function = next(node for node in ast.parse(package_cell).body
                                if isinstance(node, ast.FunctionDef) and node.name == "package_results")
        download_cell = next("".join(cell["source"]) for cell in notebook["cells"]
                             if cell["cell_type"] == "code" and "def offer_result_download" in "".join(cell["source"]))
        download_function = next(node for node in ast.parse(download_cell).body
                                 if isinstance(node, ast.FunctionDef) and node.name == "offer_result_download")
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            project = (Path(temporary) / "liger_reproduction").resolve()
            run = project / "results" / "smoke_fixture"
            (run / "figures").mkdir(parents=True)
            (run / "check.txt").write_text("packaging test fixture", encoding="utf-8")
            (run / "figures" / "nested.txt").write_text("nested result", encoding="utf-8")
            for filename in SOURCE_FILES:
                (project / filename).write_bytes((ROOT / filename).read_bytes())
            downloads = []
            google = types.ModuleType("google")
            google.__path__ = []
            colab = types.ModuleType("google.colab")
            colab.files = types.SimpleNamespace(download=downloads.append)
            namespace = {"PROJECT": project,
                         "RUN_DIRECTORY": run if absolute_run else Path("results/smoke_fixture")}
            try:
                os.chdir(temporary if change_directory else project)
                with patch.dict("sys.modules", {"google": google, "google.colab": colab}), \
                     patch.dict(os.environ, {"COLAB_RELEASE_TAG": "packaging_test"}):
                    package_namespace = {"PROJECT": project, "Path": Path, "zipfile": zipfile,
                                        "SOURCE_FILES": SOURCE_FILES}
                    package_module = ast.Module(body=[package_function], type_ignores=[])
                    download_module = ast.Module(body=[download_function], type_ignores=[])
                    with contextlib.redirect_stdout(io.StringIO()):
                        # Running twice also checks recovery after a previous archive exists.
                        exec(compile(package_module, "notebook_package_cell", "exec"), package_namespace)
                        archive = package_namespace["package_results"](run)
                        package_namespace["package_results"](run)
                        exec(compile(download_module, "notebook_download_cell", "exec"), namespace)
                        namespace["offer_result_download"](archive)
                        namespace["offer_result_download"](archive)
                archive = project / "smoke_fixture_results.zip"
                self.assertEqual(downloads, [str(archive), str(archive)])
                with zipfile.ZipFile(archive) as bundle:
                    expected = {"results/smoke_fixture/check.txt", "results/smoke_fixture/figures/nested.txt"}
                    expected.update("code/" + filename for filename in SOURCE_FILES)
                    self.assertEqual(set(bundle.namelist()), expected)
                    self.assertEqual(len(bundle.namelist()), len(expected))
                    self.assertIsNone(bundle.testzip())
                    self.assertEqual(bundle.read("results/smoke_fixture/check.txt"), b"packaging test fixture")
                    for filename in SOURCE_FILES:
                        self.assertEqual(bundle.read("code/" + filename), (ROOT / filename).read_bytes())
                self.assertEqual((run / "check.txt").read_text(), "packaging test fixture")
            finally:
                os.chdir(original_directory)

    def test_relative_run_in_project(self):
        self.check_packaging(absolute_run=False, change_directory=False)

    def test_absolute_run_in_project(self):
        self.check_packaging(absolute_run=True, change_directory=False)

    def test_relative_run_after_directory_change(self):
        self.check_packaging(absolute_run=False, change_directory=True)

    def test_absolute_run_after_directory_change(self):
        self.check_packaging(absolute_run=True, change_directory=True)

    def test_kaggle_routes_to_output_even_when_colab_is_importable(self):
        for filename in ("Kaggle_七算子与模型.ipynb",):
            notebook = json.loads((ROOT / filename).read_text())
            cell = next("".join(cell["source"]) for cell in notebook["cells"]
                        if cell["cell_type"] == "code" and "def offer_result_download" in "".join(cell["source"]))
            function = next(node for node in ast.parse(cell).body
                            if isinstance(node, ast.FunctionDef) and node.name == "offer_result_download")
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "download_helper", "exec"), namespace)
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "working"
                source = output / "nested" / "result.zip"
                source.parent.mkdir(parents=True)
                with zipfile.ZipFile(source, "w") as bundle:
                    bundle.writestr("result.txt", "download routing fixture")
                def unexpected_download(path):
                    raise AssertionError("Kaggle must use its output directory.")
                google = types.ModuleType("google")
                google.__path__ = []
                colab = types.ModuleType("google.colab")
                colab.files = types.SimpleNamespace(download=unexpected_download)
                with patch.dict("sys.modules", {"google": google, "google.colab": colab}), \
                     patch.dict(os.environ, {"COLAB_RELEASE_TAG": "also_present"}), \
                     contextlib.redirect_stdout(io.StringIO()):
                    destination = namespace["offer_result_download"](source, kaggle_root=output)
                    again = namespace["offer_result_download"](destination, kaggle_root=output)
                self.assertEqual(destination, output / "result.zip")
                self.assertEqual(destination, again)
                self.assertEqual(destination.read_bytes(), source.read_bytes())
                with zipfile.ZipFile(destination) as bundle:
                    self.assertIsNone(bundle.testzip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
