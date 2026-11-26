"""Dash component ID constants for the CARM Roofline GUI.

IDs are grouped into ``str, Enum`` classes by UI element.  Using a
``str, Enum`` means each member compares equal to its bare string value
(``NavbarID.BTN_CARM_VIEW == "btn-carm-view"``) while carrying a single
importable name for autocomplete and mypy enforcement.
"""

from __future__ import annotations

from enum import Enum


class ID(str, Enum):
    """Base class for Dash ID constants.

    ``__str__`` returns the member's value so Dash serialization and
    string formatting produce the bare string ID.
    """

    def __str__(self) -> str:
        return str(self.value)


class StoreID(ID):
    """IDs for ``dcc.Store`` components and their callback I/O."""

    ROOF_STORE = "roof-store"
    ACTIVE_PANEL = "active-panel"
    SELECTED_POINT = "roofline-selected-point"
    FOLDER_IMPORT_PAYLOAD = "folder-import-payload"
    FOLDER_IMPORT_COMPLETE = "folder-import-complete"


class FolderImportID(ID):
    """IDs for folder import feedback."""

    OVERLAY = "folder-import-overlay"
    STATUS = "folder-import-status"


class NavbarID(ID):
    """IDs for the top navigation bar."""

    BTN_CARM_VIEW = "btn-carm-view"
    BTN_BENCHMARK = "btn-benchmark"
    BTN_PROFILE = "btn-profile"
    BTN_SETTINGS = "btn-settings"
    BTN_EXPORT = "btn-export"
    WARNINGS = "navbar-warnings"
    WARNINGS_TOOLTIP = "navbar-warnings-tooltip"
    TOOLTIP_CARM_VIEW = "tooltip-carm-view"
    TOOLTIP_BENCHMARK = "tooltip-benchmark"
    TOOLTIP_PROFILE = "tooltip-profile"
    TOOLTIP_SETTINGS = "tooltip-settings"


class ProfilePanelID(ID):
    """IDs for profile configuration controls."""

    BACKEND = "profile-backend"
    COMMAND = "profile-command"
    AGGREGATION = "profile-aggregation"
    MACHINE_NAME = "profile-machine-name"
    APP_NAME = "profile-app-name"
    OUTPUT_DIR = "profile-output-dir"
    METRICS = "profile-metrics"
    ISA = "profile-isa"
    DATA_TYPE = "profile-data-type"
    MERGE_RUNS = "profile-merge-runs"
    KEEP_ARTIFACTS = "profile-keep-artifacts"
    NO_PAPI_CACHE = "profile-no-papi-cache"
    PERF_INTERVAL = "profile-perf-interval"
    START = "profile-start"
    STATUS = "profile-status"
    PROGRESS = "profile-progress"
    LOG = "profile-log"
    INTERVAL = "profile-interval"
    PAGE = "profile-page"
    JOB = "profile-job"
    COMMAND_PREVIEW = "profile-command-preview"
    ELAPSED = "profile-elapsed"
    BACKEND_OPTIONS = "profile-backend-options"
    PAPI_OPTIONS = "profile-papi-options"
    PERF_OPTIONS = "profile-perf-options"

    TOOLTIP_BACKEND = "profile-tooltip-backend"
    TOOLTIP_COMMAND = "profile-tooltip-command"
    TOOLTIP_AGGREGATION = "profile-tooltip-aggregation"
    TOOLTIP_MACHINE_NAME = "profile-tooltip-machine-name"
    TOOLTIP_APP_NAME = "profile-tooltip-app-name"
    TOOLTIP_OUTPUT_DIR = "profile-tooltip-output-dir"
    TOOLTIP_METRICS = "profile-tooltip-metrics"
    TOOLTIP_ISA = "profile-tooltip-isa"
    TOOLTIP_DATA_TYPE = "profile-tooltip-data-type"
    TOOLTIP_MERGE_RUNS = "profile-tooltip-merge-runs"
    TOOLTIP_NO_PAPI_CACHE = "profile-tooltip-no-papi-cache"
    TOOLTIP_PERF_INTERVAL = "profile-tooltip-perf-interval"
    TOOLTIP_KEEP_ARTIFACTS = "profile-tooltip-keep-artifacts"


class WelcomePanelID(ID):
    """IDs for the floating first-run welcome panel."""

    CONTAINER = "welcome-panel"
    GOT_IT = "welcome-got-it"
    DO_NOT_SHOW_AGAIN = "welcome-do-not-show-again"


class BenchmarkPanelID(ID):
    """IDs for benchmark configuration controls."""

    TEST = "benchmark-test"
    ISA = "benchmark-isa"
    DATA_TYPES = "benchmark-data-types"
    THREADS = "benchmark-threads"
    TEST_TIME = "benchmark-test-time"
    NAME = "benchmark-name"
    MEMORY_TARGET = "benchmark-memory-target"
    NUM_OPS = "benchmark-num-ops"
    INSTRUCTIONS = "benchmark-instructions"
    LD_ST_RATIO = "benchmark-ld-st-ratio"
    ARITH_MEM_RATIO = "benchmark-arith-mem-ratio"
    AI_MIN = "benchmark-ai-min"
    AI_MAX = "benchmark-ai-max"
    AI_POINTS = "benchmark-ai-points"
    MEMORY_SIZES = "benchmark-memory-sizes"
    INTERLEAVED = "benchmark-interleaved"
    TOPOLOGY = "benchmark-topology"
    VECTOR_LENGTH = "benchmark-vector-length"
    VECTOR_LMUL = "benchmark-vector-lmul"
    FREQUENCY = "benchmark-frequency"
    SET_FREQUENCY = "benchmark-set-frequency"
    COMPILER = "benchmark-compiler"
    SIMULATOR = "benchmark-simulator"
    OUTPUT_DIR = "benchmark-output-dir"
    OUTPUT_FORMATS = "benchmark-output-formats"
    DRY_RUN = "benchmark-dry-run"
    KEEP_ARTIFACTS = "benchmark-keep-artifacts"
    START = "benchmark-start"
    STATUS = "benchmark-status"
    PROGRESS = "benchmark-progress"
    LOG = "benchmark-log"
    INTERVAL = "benchmark-interval"
    PAGE = "benchmark-page"
    JOB = "benchmark-job"
    COMMAND_PREVIEW = "benchmark-command-preview"
    ELAPSED = "benchmark-elapsed"


class SidebarID(ID):
    """IDs for the sidebar container."""

    SIDEBAR_CONTENT = "sidebar-content"


class CarmViewPanelID(ID):
    """IDs for the CARM View panel (add-roof button)."""

    BTN_ADD_ROOF = "btn-add-roof"
    TOOLTIP_ADD_ROOF = "tooltip-add-roof"


class RoofCardID(ID):
    """IDs for roof configuration cards (pattern-matching type strings)."""

    BTN_REMOVE_ROOF = "btn-remove-roof"
    DROPDOWN_MACHINE = "dropdown-machine"
    DROPDOWN_ISA = "dropdown-isa"
    DROPDOWN_THREADS = "dropdown-threads"
    DROPDOWN_DATA_TYPE = "dropdown-data-type"
    DROPDOWN_COMPUTE = "dropdown-compute"
    DROPDOWN_FREQUENCY = "dropdown-frequency"
    DROPDOWN_LS_RATIO = "dropdown-ls-ratio"
    DROPDOWN_APPS = "dropdown-apps"
    BTN_COLLAPSE_ROOF = "btn-collapse-roof"
    BTN_ADVANCED_COLLAPSE = "btn-advanced-collapse"


class SettingsPanelID(ID):
    """IDs for the settings panel."""

    SWITCH_NORMALIZE = "switch-normalize"
    SLIDER_MARKER_SIZE = "slider-marker-size"
    SLIDER_MARKER_BASE_SIZE = "slider-marker-base-size"
    SWITCH_POWER2_TICKS = "switch-power2-ticks"
    DROPDOWN_ROOF_FILL_MODE = "dropdown-roof-fill-mode"
    SWITCH_SHOW_MIXED_BENCHMARKS = "switch-show-mixed-benchmarks"
    SWITCH_SHOW_ROOF_LABELS = "switch-show-roof-labels"
    SLIDER_LINE_WIDTH = "slider-line-width"
    SLIDER_FONT_SIZE_AXIS_LABEL = "slider-font-size-axis-label"
    SLIDER_FONT_SIZE_AXIS_TICK = "slider-font-size-axis-tick"
    SLIDER_FONT_SIZE_TOOLTIP = "slider-font-size-tooltip"
    SLIDER_FONT_SIZE_LEGEND = "slider-font-size-legend"
    SLIDER_LEGEND_LABEL_LENGTH = "slider-legend-label-length"


class PlotAreaID(ID):
    """IDs for the roofline plot graph."""

    CONTAINER = "roofline-plot-area"
    ROOFLINE_PLOT = "roofline-plot"
    BG_CLICK_CLEAR = "roofline-bg-click"


class ParaverID(ID):
    """IDs for the paraver time-window control."""

    SLIDER_TIME_WINDOW = "paraver-time-window"


class ExportPanelID(ID):
    """IDs for the paraver panel (export, filtering, and color controls)."""

    BTN_EXPORT_PERFORMANCE = "btn-export-performance"
    BTN_EXPORT_AI = "btn-export-ai"
    BTN_EXPORT_LDST_PERCENT = "btn-export-ldst-percent"
    BTN_EXPORT_ROOF_LABELS = "btn-export-roof-labels"
    BTN_EXPORT_REGION = "btn-export-region"
    BTN_EXPORT_PROXIMITY = "btn-export-proximity"
    STATUS_PERFORMANCE = "export-status-performance"
    STATUS_AI = "export-status-ai"
    STATUS_LDST_PERCENT = "export-status-ldst-percent"
    STATUS_ROOF_LABELS = "export-status-roof-labels"
    STATUS_REGION = "export-status-region"
    STATUS_PROXIMITY = "export-status-proximity"
    SLIDER_AI_THRESHOLD = "slider-ai-threshold"
    SLIDER_DURATION_THRESHOLD = "slider-duration-threshold"
    SLIDER_CLUSTER_DISTANCE = "slider-cluster-distance"
    CLUSTER_DISTANCE_HELP_TARGET = "cluster-distance-help-target"
    RADIO_COLOR_MODE = "radio-color-mode"
    SWITCH_SEMANTIC_WINDOW = "switch-semantic-window"
    TOOLTIP_SEMANTIC_WINDOW = "tooltip-semantic-window"
