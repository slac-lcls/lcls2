"""Tests for set_param_widget in the DRP algorithm manager panel (#415).

PyQt5 cannot be imported without the desktop GL/X11 libraries, so the widget
classes are replaced with minimal stand-ins that raise TypeError on a wrong
value type, as PyQt5 does.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path


class _SpinBox:
    def __init__(self):
        self.value = None

    def setValue(self, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("setValue(self, val: int): argument 1 has unexpected type")
        self.value = value


class _DoubleSpinBox:
    def __init__(self):
        self.value = None

    def setValue(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("setValue(self, val: float): argument 1 has unexpected type")
        self.value = value


def _load_panel(monkeypatch):
    widgets = types.ModuleType("PyQt5.QtWidgets")
    for name in (
        "QWidget", "QHBoxLayout", "QVBoxLayout", "QTreeWidget", "QTreeWidgetItem",
        "QGroupBox", "QCheckBox", "QComboBox", "QLabel", "QFormLayout", "QLineEdit",
        "QPushButton", "QMessageBox", "QSplitter", "QScrollArea",
    ):
        setattr(widgets, name, type(name, (), {}))
    widgets.QSpinBox = _SpinBox
    widgets.QDoubleSpinBox = _DoubleSpinBox
    core = types.ModuleType("PyQt5.QtCore")
    core.Qt = types.SimpleNamespace(Checked=2, UserRole=256)
    pyqt5 = types.ModuleType("PyQt5")
    pyqt5.QtWidgets = widgets
    pyqt5.QtCore = core

    plugins = types.ModuleType("psdaq.control_gui.drp_alg_plugins")
    plugins.DrpAlgParamPlugin = type("DrpAlgParamPlugin", (), {})
    plugins.load_plugin = lambda *a, **k: None
    jsonutils = types.ModuleType("psdaq.control_gui.CGJsonUtils")
    jsonutils.dict_platform = lambda *a, **k: {}

    for name, mod in {
        "PyQt5": pyqt5,
        "PyQt5.QtWidgets": widgets,
        "PyQt5.QtCore": core,
        "psdaq.control_gui.drp_alg_plugins": plugins,
        "psdaq.control_gui.CGJsonUtils": jsonutils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    path = Path(__file__).resolve().parents[1] / "control_gui" / "CGWDrpAlgManagerSplitPanel.py"
    spec = importlib.util.spec_from_file_location("drp_panel_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_float_spinbox_skips_list_value(monkeypatch, caplog):
    module = _load_panel(monkeypatch)
    widget = module.QDoubleSpinBox()
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        module.set_param_widget(widget, {"type": "FLOAT"}, [0.5, 0.8])
    assert widget.value is None
    assert "FLOAT" in caplog.text


def test_int_spinbox_skips_float_value(monkeypatch, caplog):
    module = _load_panel(monkeypatch)
    widget = module.QSpinBox()
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        module.set_param_widget(widget, {"type": "UINT32"}, 3.5)
    assert widget.value is None
    assert "UINT32" in caplog.text


def test_numeric_values_are_still_set(monkeypatch):
    module = _load_panel(monkeypatch)
    int_widget = module.QSpinBox()
    module.set_param_widget(int_widget, {"type": "UINT32"}, 4)
    assert int_widget.value == 4
    float_widget = module.QDoubleSpinBox()
    module.set_param_widget(float_widget, {"type": "FLOAT"}, 1.5)
    assert float_widget.value == 1.5


def test_mismatch_warning_names_the_parameter(monkeypatch, caplog):
    module = _load_panel(monkeypatch)
    widget = module.QDoubleSpinBox()
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        module.set_param_widget(widget, {"type": "FLOAT"}, [0.5, 0.8], name="threshold")
    assert widget.value is None
    assert "threshold" in caplog.text
