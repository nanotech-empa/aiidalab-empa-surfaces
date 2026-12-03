from functools import partial, reduce

import ipywidgets as ipw
import numpy as np
import traitlets as tr
from aiida import common, orm
from ase import Atoms
from IPython.display import clear_output, display

from ..utils.atom_indices import string_range_to_list
from ..utils.cp2k_input_validity import validate_input
from ..utils.neb_resources import at_least
from . import analyze_structure, constraints, stack
from .electrostatics import PoissonSettingsWidget


def cp2k_bool(value):
    return ".TRUE." if value else ".FALSE."


STYLE = {"description_width": "120px"}
LAYOUT = {"width": "70%"}
LAYOUT2 = {"width": "35%"}

# Shared by every NEB band setting, so they line up in one column instead of
# being spread across two half-width boxes with the labels pulled apart.
SETTING_STYLE = {"description_width": "150px"}
SETTING_LAYOUT = {"width": "330px"}


class InputDetails(ipw.VBox):
    structure = tr.Instance(Atoms, allow_none=True)  # needed for colvars
    structure_manager = tr.Any(allow_none=True)  # the structure browser, set by the app
    neb_state = tr.Dict()  # NEB replica setup, survives section rebuilds
    selected_code = tr.Union([tr.Unicode(), tr.Instance(orm.Code)], allow_none=True)
    details = tr.Dict()
    protocol = tr.Unicode()
    to_fix = tr.List()
    do_cell_opt = tr.Bool()
    uks = tr.Bool()
    net_charge = tr.Int()
    neb = tr.Bool()  # Set by app in case of neb calculation, to be linked to resources.
    replica = tr.Bool()  # Set by app in case of replica chain calculation.
    phonons = tr.Bool()  # Set by app in case of phonons calculation
    n_replica_trait = (
        tr.Int()
    )  # To be linked to resources used only if neb = True or phonons = True
    nproc_replica_trait = tr.Int()  # To be linked from resources to input_details  used only if neb = True or phonons = True
    n_replica_per_group_trait = (
        tr.Int()
    )  # To be linked to resources used only if neb = True

    def __init__(
        self,
        structure_info_separate=False,
    ):
        """
        Arguments:
            structure_info_separate (bool): expose structure_info for display beside
                the structure editor instead of among the calculation inputs.
            sections(list): list of tuples each containing the displayed name of an input section and the
                section object. Each object should containt 'structure' trait pointing to the imported
                structure. The trait will be linked to 'structure' trait of this class.
        """
        # Displaying input sections.
        self.output = ipw.Output()
        self.structure_info = StructureInfoWidget()
        self._structure_info_separate = structure_info_separate
        tr.dlink((self, "details"), (self.structure_info, "details"))
        self.electrostatics = PoissonSettingsWidget(
            self._publish_electrostatic_structure,
            self._isolation_geometries,
            self._effective_electrostatics,
        )
        self.displayed_sections = []
        self._section_links = []
        # self.neb = False

        self.strusture_analyzer = analyze_structure.StructureAnalyzer()
        tr.dlink((self, "structure"), (self.strusture_analyzer, "structure"))
        tr.dlink((self.strusture_analyzer, "details"), (self, "details"))

        super().__init__(children=[self.electrostatics, self.output])

    def _publish_electrostatic_structure(self, atoms):
        if self.structure_manager is not None:
            self.structure_manager.structure = atoms
        else:
            self.structure = atoms

    def _effective_electrostatics(self):
        restart = self.neb_state.get("restart_from", "") if self.neb else ""
        if restart:
            # Resolve on each call; no ORM node is retained in widget state.
            try:
                node, _, _ = NebWidget._validated_restart_source(restart)
                return node.inputs.dft_params.get_dict()
            except (common.NotExistent, AttributeError) as exc:
                raise ValueError(
                    "Choose a valid NEB restart to determine inherited electrostatics"
                ) from exc
        return {"periodic": "XYZ"}

    def _isolation_geometries(self):
        if not self.neb:
            return None
        section = next(
            (s for s in self.displayed_sections if isinstance(s, NebWidget)), None
        )
        if section is None:
            raise ValueError(
                "Select the NEB input replicas before preparing their common cell"
            )
        params = section.return_dict()
        if "restart_from" in params:
            raise ValueError(
                "NEB restart retains its original cell and electrostatics; prepare a new band to change them"
            )
        ids = [params["initial_uuid"], *params.get("replica_uuids", [])]
        return [orm.load_node(identifier).get_ase() for identifier in ids]

    @tr.observe("neb_state")
    def _observe_isolation_neb_state(self, _=None):
        if hasattr(self, "electrostatics") and self.neb:
            if self.electrostatics.active.value:
                self.electrostatics.active.value = False
            self.electrostatics._refresh()

    def prepare_neb_structures(self, parameters):
        """Create explicitly requested replicas with one shared cell and translation."""
        ids = [parameters["initial_uuid"], *parameters.get("replica_uuids", [])]
        if not self.electrostatics.active.value:
            return [orm.load_node(identifier) for identifier in ids]
        from ..utils.electrostatics import apply_cell_plan

        self.electrostatics.return_dict()
        prepared = self.electrostatics.prepared_geometries
        result = []
        for identifier, atoms in zip(ids, prepared, strict=True):
            source = orm.load_node(identifier)
            original = source.get_ase()
            plan = orm.Dict(
                dict={
                    "cell": atoms.cell.tolist(),
                    "translation": (
                        atoms.positions[0] - original.positions[0]
                    ).tolist(),
                    "pbc": atoms.pbc.tolist(),
                }
            )
            result.append(apply_cell_plan(source, plan))
        return result

    @tr.default("neb")
    def _default_neb(self):
        return False

    @tr.default("phonons")
    def _default_phonons(self):
        return False

    @tr.default("n_replica_trait")
    def _default_n_proc_replica(self):
        return 2 if self.neb else 1

    @tr.default("n_replica_per_group_trait")
    def _default_n_replica_per_group_trait(self):
        return 1

    @tr.observe("details", "neb", "replica", "phonons")
    def _observe_details(self, _=None):
        if self.electrostatics.publishing:
            return
        # Retired sections must not echo state into their replacements.
        for link in self._section_links:
            link.unlink()
        self._section_links.clear()
        self.electrostatics.set_structure(self.structure, self.details)
        self.to_fix = []
        self.net_charge = 0
        self.do_cell_opt = False
        self.uks = False
        with self.output:
            clear_output()
            if self.details:
                sys_type = self.details["system_type"]
                if self.neb:
                    sys_type = "Neb"
                if self.replica:
                    sys_type = "Replica"
                if self.phonons:
                    sys_type = "Phonons"
            else:
                sys_type = "None"

            self.displayed_sections = []
            add_children = []
            for sec in SECTIONS_TO_DISPLAY[sys_type]:
                if sec is StructureInfoWidget:
                    if self._structure_info_separate:
                        continue
                    section = self.structure_info
                else:
                    section = sec()
                if sec is not StructureInfoWidget and hasattr(
                    section, "traits_to_link"
                ):
                    for trait in section.traits_to_link():
                        self._section_links.append(
                            tr.link((self, trait), (section, trait))
                        )
                self.displayed_sections.append(section)
            display(ipw.VBox(add_children + self.displayed_sections))
        self.electrostatics._refresh()

    def return_final_dictionary(self):
        final_dictionary = {
            "elements": self.details["all_elements"],
            "system_type": self.details["system_type"],
        }

        # Retrieve all widgets values.
        for section in self.displayed_sections:
            try:
                to_add = section.return_dict()
            except ValueError as exc:
                return False, str(exc), final_dictionary
            if to_add:
                for key in to_add.keys():
                    if key in final_dictionary.keys():
                        final_dictionary[key].update(to_add[key])
                    else:
                        final_dictionary[key] = to_add[key]

        try:
            final_dictionary.setdefault("dft_params", {}).update(
                self.electrostatics.return_dict()["dft_params"]
            )
        except ValueError as exc:
            return False, str(exc), final_dictionary

        if self.neb and "restart_from" in final_dictionary:
            restart = orm.load_node(final_dictionary["restart_from"])
            final_dictionary["dft_params"] = restart.inputs.dft_params.get_dict()

        # Check input validity.
        can_submit, error_msg = validate_input(self.details, final_dictionary)

        # print(self.final_dictionary)
        return can_submit, error_msg, final_dictionary


class DescriptionWidget(ipw.Text):
    def __init__(self):
        super().__init__(
            description="Process description: ",
            value="",
            placeholder="Type the name here.",
            style={"description_width": "120px"},
            layout={"width": "70%"},
        )

    def return_dict(self):
        return {"description": self.value}


class StructureInfoWidget(ipw.Accordion):
    details = tr.Dict()

    def __init__(self):
        self.info = ipw.Output()

        super().__init__(children=[ipw.VBox([self.info])], selected_index=None)
        self.set_title(0, "Structure details")
        self.layout.display = "none"

    @tr.observe("details")
    def _observe_details(self, _=None):
        self.layout.display = "" if self.details else "none"
        with self.info:
            clear_output()
            if self.details:
                print(self.details["summary"])

    def traits_to_link(self):
        return ["details"]

    def return_dict(self):
        return {}


class VdwSelectorWidget(ipw.Checkbox):
    def __init__(self):
        super().__init__(
            value=True,
            description="Dispersion Corrections",
            tooltip="VDW_POTENTIAL",
            style={"description_width": "120px"},
        )

    def return_dict(self):
        return {"dft_params": {"vdw": self.value}}

    def traits_to_link(self):
        return []


class ReplicaWidget(ipw.VBox):
    def __init__(self):
        self.restart_from = ipw.Text(
            description="Restart from PK:",
            value="",
            style={"description_width": "120px"},
            layout={"width": "340px"},
        )
        info1 = ipw.HTML(
            value="""If you want to restart from a previous Replica calculation, please enter the PK of the replica calculation.<br>
            Define all CVs using <strong style='color: green;'>'Add constraint'</strong> at least one has to be defined. Check that the automatically provided value for the CVs matches the selected geometry<br>
            Define the final value that each CV should reach<br>
            Define the increment for each CV (e.g. 0.05 to increase a bond length)<br>
            If you do not want a CV to evolve set 0.0 as increment, still adjustments in the CV value may occurr<br>""",
            layout={"width": "70%"},
        )
        self.CVs_targets = ipw.Text(
            description="CVs targets",
            value="",
            style={"description_width": "120px"},
            layout={"width": "70%"},
        )
        self.CVs_increments = ipw.Text(
            description="CVs increments",
            value="",
            style={"description_width": "120px"},
            layout={"width": "70%"},
        )
        super().__init__(
            children=[info1, self.CVs_targets, self.CVs_increments, self.restart_from],
        )

    def return_dict(self):
        the_dict = {}
        if self.restart_from.value:
            the_dict["restart_from"] = orm.load_node(self.restart_from.value).uuid
        the_dict["sys_params"] = {
            "colvars_targets": [float(i) for i in self.CVs_targets.value.split()],
            "colvars_increments": [float(i) for i in self.CVs_increments.value.split()],
        }
        return the_dict

    def traits_to_link(self):
        return []


def validate_replica_pair(previous, current):
    """Check that two consecutive replicas describe the same atoms in the same order.

    Takes ``ase.Atoms`` rather than AiiDA nodes so it is testable without a
    profile. Returns ``(ok, message)``; ``message`` is empty when ``ok``.
    """
    if len(previous) != len(current):
        return False, f"Atom count changed: {len(previous)} -> {len(current)}."

    # ase keeps atomic numbers as a numpy array, so compare those rather than
    # building two lists of symbol strings and walking them in Python.
    differing = np.flatnonzero(previous.numbers != current.numbers)
    if differing.size:
        index = int(differing[0])
        return (
            False,
            f"Atom order changed at index {index}: "
            f"{previous.symbols[index]} -> {current.symbols[index]}.",
        )
    return True, ""


def compare_replica_cells(previous, current):
    """Describe how two replicas' cells differ; empty string when they match."""
    differences = []
    if list(previous.pbc) != list(current.pbc):
        differences.append("PBC differs")
    if not np.allclose(previous.cell.array, current.cell.array):
        differences.append("cell differs")
    return ", ".join(differences)


def interpolate_replicas(first, last, coefficient):
    """Geometry ``coefficient`` of the way from ``first`` to ``last``.

    Separate from the widget so it can be tested without an AiiDA profile.
    """
    interpolated = first.copy()
    interpolated.positions = (
        1.0 - coefficient
    ) * first.positions + coefficient * last.positions
    return interpolated


def _colored(text, color):
    return f"<span style='color:{color}'>{text}</span>"


class NebReplicaRow(ipw.VBox):
    """One replica: its PK, the ways to fill it in, and its status.

    Every replica is entered the same way. The endpoints differ only in that
    they carry fewer buttons: nothing is inserted after the last replica, and
    neither endpoint can be removed.
    """

    def __init__(
        self, parent, name, pk=0, can_insert=True, can_remove=True, can_interpolate=True
    ):
        self.parent = parent
        self.pk = ipw.IntText(
            value=pk,
            style={"description_width": "120px"},
            # 120px of that is the description; the rest holds nine digits plus
            # the spinner, which is more PK than this database will ever reach.
            layout={"width": "220px"},
        )
        self.from_current = ipw.Button(
            description="From viewer",
            tooltip="Take the structure currently shown in the structure "
            "browser, storing it first if it is not stored yet",
            layout={"width": "110px"},
        )
        self.show = ipw.Button(description="Show", layout={"width": "70px"})
        self.insert = ipw.Button(
            icon="plus",
            button_style="success",
            tooltip="Insert an empty replica below this one",
            layout={"width": "45px"},
        )
        self.remove = ipw.Button(
            icon="times",
            button_style="danger",
            tooltip="Remove this replica",
            layout={"width": "45px"},
        )
        # Bounded just short of the neighbours themselves: at 0 or 1 the new
        # replica duplicates one of them, and beyond that the band folds back
        # on itself - which CP2K runs quite happily, at full cost, for nonsense.
        # Anywhere in between is legitimate, however close to an end.
        self.factor = ipw.BoundedFloatText(
            value=0.5,
            min=0.001,
            max=0.999,
            step=0.1,
            description="Factor:",
            tooltip=(
                "Where this replica sits between the ones above and below: "
                "0.5 is the midpoint, lower is nearer the one above."
            ),
            style={"description_width": "55px"},
            layout={"width": "130px"},
        )
        self.interpolate = ipw.Button(
            description="Interpolate",
            layout={"width": "110px"},
        )
        self.interpolation_box = (
            ipw.HBox([self.factor, self.interpolate]) if can_interpolate else None
        )
        # Ends the line: distance to the replica above, and anything wrong with
        # this one. Replaces the summary table, which repeated the PK and the
        # name already shown on the row.
        self.info = ipw.HTML(layout={"width": "auto"})
        # Second line, for the rare failure. Collapsed while empty so a healthy
        # row is exactly one line tall.
        self.status = ipw.HTML(layout={"width": "95%", "display": "none"})
        self.rename(name)

        # Observers are attached last so that the values passed in above do not
        # fire them while the parent is still rebuilding its row list.
        self.pk.observe(self.parent.update_replica_info, "value")
        for button, action in (
            (self.from_current, self.parent.set_row_from_current),
            (self.show, self.parent.show_row),
            (self.insert, self.parent.insert_row_below),
            (self.remove, self.parent.remove_row),
            (self.interpolate, self.parent.interpolate_row),
        ):
            button.on_click(partial(self.parent.run_handler, self, action))

        buttons = [self.from_current, self.show]
        if can_insert:
            buttons.append(self.insert)
        if can_remove:
            buttons.append(self.remove)
        if self.interpolation_box is not None:
            buttons.append(self.interpolation_box)
        # The buttons sit in a fixed-width box so that the info at the end of
        # the line starts at the same place on every row. Rows carry different
        # buttons - no remove on an endpoint, no interpolation once filled in -
        # and without this the info column would step in and out with them.
        super().__init__(
            children=[
                ipw.HBox(
                    [self.pk, ipw.HBox(buttons, layout={"width": "540px"}), self.info],
                    layout={"align_items": "center"},
                ),
                self.status,
            ]
        )

    def rename(self, name):
        """Positions shift as replicas are inserted and removed."""
        self.name = name
        self.pk.description = f"{name} PK:"

    def set_info(self, text, color):
        self.info.value = _colored(text, color) if text else ""

    def set_status(self, text, color):
        self.status.value = _colored(text, color) if text else ""
        self.status.layout.display = "block" if text else "none"

    def show_interpolation(self, visible, missing):
        """A filled row hides the controls because interpolating would discard
        the PK the user chose. A row that cannot be built yet keeps them greyed:
        hiding them would leave no sign the capability exists, while a dead
        button can say in its tooltip why it is deactivated.
        """
        if self.interpolation_box is None:
            return
        self.interpolation_box.layout.display = "flex" if visible else "none"
        self.factor.disabled = self.interpolate.disabled = bool(missing)
        self.interpolate.tooltip = (
            f"Inactive: needs a defined replica above and below - "
            f"{missing} still missing."
            if missing
            else "Build this replica between the ones above and below"
        )

    def get_node(self):
        """The replica this row points at, as ``(node, problem)``.

        A mistyped PK is a normal thing to do and must not blow up the table
        rendering, so failures come back as text rather than as exceptions -
        this runs from a traitlets observer, where an exception would escape as
        a traceback in the notebook. Any PK loads, so the node is checked for
        the geometry everything downstream reads rather than for a particular
        class - several node types carry one.
        """
        pk = self.pk.value
        if not pk:
            return None, ""
        try:
            node = orm.load_node(int(pk))
        except Exception as exc:  # noqa: BLE001 - NotExistent, ValueError, ...
            return None, f"Cannot load PK {pk}: {exc}"
        if not hasattr(node, "get_ase"):
            return None, f"PK {pk} is a {type(node).__name__}, which has no geometry"
        return node, ""


class NebWidget(ipw.VBox):
    structure_manager = tr.Any(allow_none=True)
    neb_state = tr.Dict()
    n_replica_trait = tr.Int()
    nproc_replica_trait = tr.Int()
    n_replica_per_group_trait = tr.Int()

    def __init__(self):
        self.restart_from = ipw.Text(
            description="Restart from PK:",
            value="",
            continuous_update=False,  # We don't want continues updates while typing.
            style={"description_width": "150px"},
            layout={"width": "90%"},
        )
        # Says what a restart PK does; the band-building guidance lives inside
        # the box below, so it disappears together with what it describes.
        self.restart_info = ipw.HTML(layout={"width": "90%"})
        # The endpoints are ordinary rows, built once and outliving the
        # intermediate ones. An endpoint has nothing beyond it, so it cannot be
        # interpolated, removed, or inserted after.
        self.initial_row = NebReplicaRow(
            self, "Initial", can_remove=False, can_interpolate=False
        )
        self.last_row = NebReplicaRow(
            self, "Last", can_insert=False, can_remove=False, can_interpolate=False
        )
        self.rows_box = ipw.VBox()

        self.align_frames = ipw.Checkbox(
            description="Align Frames",
            value=False,
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.rotate_frames = ipw.Checkbox(
            description="Rotate Frames",
            value=False,
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.optimize_endpoints = ipw.Checkbox(
            description="Optimize Endpoints",
            value=False,
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.band_type = ipw.Dropdown(
            options=["CI-NEB"],
            description="Band Type",
            value="CI-NEB",
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.k_spring = ipw.Text(
            description="Spring constant",
            value="0.05",
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.nproc_rep = ipw.HTML(
            description="# processors / rep",
            value="324",
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        # `min` does not stay at 2 - update_replica_info raises it to the
        # number of replicas actually given, the fewest CP2K can run.
        self.n_replica = ipw.BoundedIntText(
            description="# of replica",
            value=2,
            min=2,
            max=1000,
            style={"description_width": "initial"},
            layout={"width": "200px"},
        )
        self.n_replica_info = ipw.HTML(layout={"width": "70%"})
        # Options are deliberately left empty here: they are derived from the
        # replica count by _update_replica_per_group_options, and a literal list
        # would be a second, immediately-overwritten statement of the same fact.
        self.n_replica_per_group = ipw.Dropdown(
            description="# rep / group",
            options=[],
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.nsteps_it = ipw.Text(
            description="Steps before CI",
            value="5",
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )

        self.max_automatic_restarts = ipw.IntText(
            description="Max automatic restarts",
            value=0,
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.barrier_threshold_ev = ipw.Text(
            description="Barrier threshold (eV)",
            placeholder="Required for automatic restarts",
            style=SETTING_STYLE,
            layout=SETTING_LAYOUT,
        )
        self.replica_rows = []
        self._updating_from_state = False
        # How many replicas a restart brings with it, cached so the floor below
        # does not reload the node on every redraw. None when not restarting.
        self._restart_replica_count = None

        # Everything that defines the band, so a restart can hide it in one go.
        # Hidden by a restart, which supplies the band instead. The count below
        # stays: CP2K still interpolates above whatever it inherits.
        self.replica_box = ipw.VBox(
            [
                # Inside the hidden box, so it goes with what it introduces.
                ipw.HTML(
                    "<div style='display:flex; align-items:center; gap:8px;"
                    " color:gray; width:90%;'>"
                    "<hr style='flex:1; border:none; border-top:1px solid #ddd;'>"
                    "OR build the band below"
                    "<hr style='flex:1; border:none; border-top:1px solid #ddd;'>"
                    "</div>"
                ),
                self.initial_row,
                self.rows_box,
                self.last_row,
            ]
        )
        # The band size belongs with the replicas that define it, not in the
        # settings tab: it is the control that says how many more CP2K should
        # interpolate.
        self.count_box = ipw.HBox([self.n_replica, self.n_replica_info])

        self.n_replica.observe(self.on_n_replica_change, "value")
        self.n_replica_per_group.observe(self.on_n_replica_per_group_change, "value")
        self.restart_from.observe(self.on_restart_change, "value")
        for widget in (
            self.restart_from,
            self.align_frames,
            self.rotate_frames,
            self.optimize_endpoints,
            self.band_type,
            self.k_spring,
            self.nsteps_it,
            self.max_automatic_restarts,
            self.barrier_threshold_ev,
        ):
            widget.observe(self._sync_state, "value")

        # The restart field sits with the replicas because it replaces them.
        self.tabs = ipw.Tab(
            children=[
                ipw.VBox(
                    [
                        self.restart_from,
                        self.restart_info,
                        self.replica_box,
                        self.count_box,
                    ]
                ),
                # Fixed-width columns, not 50% each: stretching them is what
                # pulled the labels away from their fields.
                ipw.HBox(
                    [
                        ipw.VBox(
                            [
                                self.band_type,
                                self.k_spring,
                                self.nsteps_it,
                                self.max_automatic_restarts,
                                self.barrier_threshold_ev,
                                self.n_replica_per_group,
                            ]
                        ),
                        ipw.VBox(
                            [
                                self.align_frames,
                                self.rotate_frames,
                                self.optimize_endpoints,
                                self.nproc_rep,
                            ],
                            layout={"margin": "0 0 0 30px"},
                        ),
                    ]
                ),
            ]
        )
        self.tabs.set_title(0, "Replicas")
        self.tabs.set_title(1, "Advanced settings")

        super().__init__(children=[self.tabs])
        self._refresh_rows()
        self.on_restart_change()

    def run_handler(self, row, action, _button=None):
        """Run ``action(row)``, reporting any failure on the row itself.

        ipywidgets swallows exceptions raised inside ``on_click``, so without
        this a failed click does nothing at all with no explanation. ``_button``
        is the widget ipywidgets passes back, which none of the handlers want.
        """
        try:
            row.set_status("", "")
            action(row)
        except Exception as exc:  # noqa: BLE001 - anything reaching here is user-facing
            row.set_status(exc, "red")

    # ------------------------------------------------------------------
    # Restarting a previous NEB
    # ------------------------------------------------------------------

    def _restart_source(self):
        return self._validated_restart_source(self.restart_from.value)

    @staticmethod
    def _validated_restart_source(pk):
        """The calculation being restarted: its structure and its replica count.

        A restart reuses that calculation's optimised replicas, so the band is
        not built here at all - but the workchain still needs ``structure``,
        which supplies the tags written into every replica file. Taking it from
        the calculation being restarted keeps it consistent with those replicas.
        """
        try:
            node = orm.load_node(pk)
            structure = node.inputs.structure
            n_replica = node.inputs.neb_params["number_of_replica"]
        except Exception as exc:  # noqa: BLE001 - NotExistent, AttributeError, KeyError
            raise ValueError(f"PK {pk} is not a NEB calculation: {exc}") from exc

        # The workchain reads opt_replica_000..N-1 off this node. One that is
        # still running, or that failed, has the inputs read above but not
        # these outputs, and would only blow up once submitted.
        if not all(
            hasattr(node.outputs, f"opt_replica_{i:03d}") for i in range(n_replica)
        ):
            raise ValueError(
                f"NEB {pk} has no optimised replicas to restart from - it may "
                "still be running, or have failed."
            )
        return node, structure, n_replica

    def on_restart_change(self, _=None):
        """Hide the band builder while a restart PK is present."""
        restarting = bool(self.restart_from.value.strip())
        self.replica_box.layout.display = "none" if restarting else "flex"
        if not restarting:
            self._restart_replica_count = None
            self.restart_info.value = ""
            self.update_replica_info()
            return
        try:
            _, structure, n_replica = self._restart_source()
        except ValueError as exc:
            self._restart_replica_count = None
            self.restart_info.value = _colored(exc, "red")
            self.update_replica_info()
            return
        # Becomes the floor for "# of replica": those replicas are written out
        # as &REPLICA sections, and CP2K cannot run fewer than it is given.
        self._restart_replica_count = n_replica
        self.restart_info.value = _colored(
            f"Restarting from PK {self.restart_from.value}: {n_replica} replicas, "
            f"structure PK {structure.pk}. Its optimised replicas are reused, so "
            "there is no band to define here - but you can ask for more below, "
            "and CP2K will bisect the widest gaps to reach that many.",
            "gray",
        )
        self.update_replica_info()

    # ------------------------------------------------------------------
    # Structure browser
    # ------------------------------------------------------------------

    def set_row_from_current(self, row):
        """Point ``row`` at the structure the browser shows, storing it if needed.

        An upload, a SMILES build or an edit has no PK until it is stored, and
        the row has nowhere to put anything else - so the click is what commits
        such a structure to the database.
        """
        if self.structure_manager is None:
            raise ValueError("No structure browser is connected to this form.")
        node = self.structure_manager.structure_node
        if node is None or not node.is_stored:
            if self.structure_manager.structure is None:
                raise ValueError("No structure is currently visualized.")
            node = orm.StructureData(ase=self.structure_manager.structure).store()
        row.pk.value = node.pk

    def show_row(self, row):
        node, problem = row.get_node()
        if problem:
            raise ValueError(problem)
        if node is None:
            raise ValueError(f"{row.name} replica is not defined.")
        if self.structure_manager is None:
            raise ValueError("No structure browser is connected to this form.")
        self.structure_manager.input_structure = node

    # ------------------------------------------------------------------
    # Replica sequence
    # ------------------------------------------------------------------

    def all_rows(self):
        """Every replica row in order: initial, the intermediates, last."""
        return [self.initial_row, *self.replica_rows, self.last_row]

    @staticmethod
    def _nearest_defined(nodes, position):
        """The nearest defined replica on each side of ``position``.

        Empty rows are skipped over, so a row can be interpolated between
        neighbours that are not adjacent to it.
        """
        return (
            next((n for n in reversed(nodes[:position]) if n is not None), None),
            next((n for n in nodes[position + 1 :] if n is not None), None),
        )

    def _refresh_rows(self):
        """Renumber the intermediate rows and show them."""
        for position, row in enumerate(self.replica_rows, start=1):
            row.rename(f"Intermediate {position}")
        self.rows_box.children = self.replica_rows
        self.update_replica_info()

    def insert_row_below(self, row):
        """Add an empty replica below ``row``, for Interpolate or a PK to fill."""
        index = 0 if row is self.initial_row else self.replica_rows.index(row) + 1
        self.replica_rows.insert(index, NebReplicaRow(self, ""))
        self._refresh_rows()

    @staticmethod
    def _missing_ends(before, after):
        """Name the band ends still undefined, or "" when both are defined."""
        names = []
        if before is None:
            names.append("Initial")
        if after is None:
            names.append("Last")
        return " and ".join(names)

    def interpolate_row(self, row):
        rows = self.all_rows()
        nodes = [other.get_node()[0] for other in rows]
        before, after = self._nearest_defined(nodes, rows.index(row))
        first, last = before.get_ase(), after.get_ase()
        ok, message = validate_replica_pair(first, last)
        if not ok:
            raise ValueError(message)

        node = orm.StructureData(
            ase=interpolate_replicas(first, last, row.factor.value)
        ).store()
        node.label = "NEB interpolated replica"
        row.pk.value = node.pk

    def remove_row(self, row):
        self.replica_rows.remove(row)
        self._refresh_rows()

    def validate_replicas(self):
        """Return every replica node in order, raising if the chain is unusable."""
        nodes = []
        previous_row = previous_atoms = None
        for row in self.all_rows():
            node, problem = row.get_node()
            if problem:
                raise ValueError(f"{row.name} replica: {problem}")
            if node is None:
                raise ValueError(f"{row.name} replica is not defined.")
            atoms = node.get_ase()
            nodes.append(node)
            if previous_atoms is not None:
                ok, message = validate_replica_pair(previous_atoms, atoms)
                if not ok:
                    raise ValueError(f"{row.name} vs {previous_row.name}: {message}")
            previous_row, previous_atoms = row, atoms
        return nodes

    # ------------------------------------------------------------------
    # Row info and derived quantities
    # ------------------------------------------------------------------

    def _describe_row(self, row, node, problem, previous):
        """Put what is wrong with this replica, or its distance, at the end of it."""
        if problem:
            row.set_info(problem, "red")
            return
        if node is None:
            row.set_info("missing", "red")
            return
        if previous is None:
            # Nothing above it to measure from; a bare PK is the whole story.
            row.set_info("", "gray")
            return

        previous_atoms, current_atoms = previous.get_ase(), node.get_ase()
        ok, message = validate_replica_pair(previous_atoms, current_atoms)
        if not ok:
            row.set_info(message, "red")
            return

        warning = compare_replica_cells(previous_atoms, current_atoms)
        distance = np.linalg.norm(previous_atoms.positions - current_atoms.positions)
        row.set_info(
            f"&Delta; {distance:.3f} &#8491;"
            + (f" &middot; {warning}" if warning else ""),
            "orange" if warning else "gray",
        )

    def update_replica_info(self, _=None):
        # One &REPLICA section is written per replica handed to CP2K, and it
        # cannot run fewer than that; above the floor it interpolates. A restart
        # sets the floor, otherwise the rows do - they still exist while
        # restarting, hidden and not submitted, so they must not set it then.
        rows = self.all_rows()
        floor = self._restart_replica_count or len(rows)
        self.n_replica.min = floor
        self.n_replica_trait = self.n_replica.value

        # Loaded once and reused below: get_node hits the database, and the
        # neighbour scan needs every node again.
        loaded = [row.get_node() for row in rows]
        nodes = [node for node, _ in loaded]
        previous = None
        for position, (row, (node, problem)) in enumerate(zip(rows, loaded)):
            # One boundary per row. This method runs from traitlets observers,
            # where an exception escapes as a traceback in the notebook instead
            # of reaching the form - so a replica that cannot be described has
            # to say so on its own row and leave the others alone.
            try:
                self._describe_row(row, node, problem, previous)
                row.show_interpolation(
                    visible=node is None,
                    missing=self._missing_ends(*self._nearest_defined(nodes, position)),
                )
            except Exception as exc:  # noqa: BLE001 - anything here is user-facing
                row.set_info(f"Cannot read this replica: {exc}", "red")
            if node is not None:
                previous = node

        interpolated = self.n_replica.value - floor
        source = (
            "inherited from the restart"
            if self._restart_replica_count is not None
            else "defined above"
        )
        self.n_replica_info.value = _colored(
            f"{floor} {source}"
            + (
                f", {interpolated} interpolated by CP2K, which bisects the widest "
                "gap in the band until it has this many."
                if interpolated
                else " - raise this to have CP2K interpolate the rest."
            ),
            "gray",
        )

        self._sync_state()

    # ------------------------------------------------------------------
    # Traits
    # ------------------------------------------------------------------

    def return_dict(self):
        the_dict = {}
        if self.restart_from.value != "":
            # A restart reuses that calculation's replicas and its structure, so
            # the band builder is not read here - but its replicas still become
            # &REPLICA sections, so they still set the floor for the count.
            restart_node, structure, n_previous = self._restart_source()
            the_dict["restart_from"] = restart_node.uuid
            nodes = [structure]
            floor = n_previous
            floor_source = f"replicas inherited from PK {self.restart_from.value}"
        else:
            nodes = self.validate_replicas()
            floor = len(nodes)
            floor_source = "replicas provided"

        # CP2K interpolates beyond the replicas it is given, but cannot run
        # fewer. The field's `min` normally enforces that, but it goes stale
        # when a restart PK was entered before that calculation finished: the
        # floor stayed at the row count, and nothing re-reads the node until
        # here.
        n_replica = self.n_replica.value
        if n_replica < floor:
            raise ValueError(
                f"# of replica is {n_replica}, below the {floor} {floor_source}. "
                "Raise it."
            )

        budget = self.max_automatic_restarts.value
        if budget < 0:
            raise ValueError("Max automatic restarts must be nonnegative.")
        if budget:
            try:
                threshold = float(self.barrier_threshold_ev.value)
            except ValueError:
                threshold = np.nan
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("Enter a positive finite barrier threshold in eV.")
            the_dict["max_automatic_restarts"] = budget
            the_dict["barrier_threshold_ev"] = threshold
        the_dict["initial_uuid"] = nodes[0].uuid
        the_dict["neb_params"] = {
            "align_frames": cp2k_bool(self.align_frames.value),
            "rotate_frames": cp2k_bool(self.rotate_frames.value),
            "band_type": self.band_type.value,
            "k_spring": self.k_spring.value,
            "nproc_rep": at_least(self.nproc_rep.value),
            "number_of_replica": n_replica,
            "nsteps_it": int(self.nsteps_it.value),
            "optimize_end_points": cp2k_bool(self.optimize_endpoints.value),
        }
        if len(nodes) > 1:
            the_dict["replica_uuids"] = [node.uuid for node in nodes[1:]]

        return the_dict

    @tr.observe("nproc_replica_trait")
    def _observe_nproc_replica_trait(self, _=None):
        self.nproc_rep.value = str(at_least(self.nproc_replica_trait))

    def on_n_replica_change(self, _=None):
        self.n_replica_trait = self.n_replica.value
        # Redraws the table, whose footer reports how many CP2K will add.
        self.update_replica_info()

    @tr.observe("n_replica_trait")
    def _observe_n_replica_trait(self, _=None):
        # An external write - InputDetails pushes its default in when the
        # section is linked - is clamped to the replicas actually provided
        # rather than displayed as a number the band cannot have.
        self.n_replica.value = self.n_replica_trait
        if self.n_replica_trait != self.n_replica.value:
            self.n_replica_trait = self.n_replica.value
            return

        # Whatever divides the count is a valid "# rep / group"; keep the
        # selection when it still does. Trial division is plainer than
        # square-root-and-pair, and faster for counts this small. The count is
        # at least the floor by the clamp above, so this is never empty.
        divisors = [
            d
            for d in range(1, self.n_replica_trait + 1)
            if self.n_replica_trait % d == 0
        ]
        # The linked model may arrive before the matching divisor options.
        previous = self.n_replica_per_group_trait
        self.n_replica_per_group.options = divisors
        self.n_replica_per_group.value = previous if previous in divisors else 1

    @tr.observe("n_replica_per_group_trait")
    def _observe_n_replica_per_group_trait(self, _=None):
        # InputDetails restores this trait when Show rebuilds the section.
        value = self.n_replica_per_group_trait
        if value in self.n_replica_per_group.options:
            self.n_replica_per_group.value = value

    def on_n_replica_per_group_change(self, _=None):
        if self.n_replica_per_group.value is not None:
            self.n_replica_per_group_trait = self.n_replica_per_group.value

    # ------------------------------------------------------------------
    # State persistence across input-section rebuilds
    # ------------------------------------------------------------------

    # Settings that round-trip by name. Listing them once means the read and
    # the write sides cannot drift apart.
    _STATE_WIDGETS = (
        "restart_from",
        "align_frames",
        "rotate_frames",
        "optimize_endpoints",
        "band_type",
        "k_spring",
        "nsteps_it",
        "max_automatic_restarts",
        "barrier_threshold_ev",
    )

    def _current_state(self):
        """The replica setup, for round-tripping through InputDetails.

        InputDetails rebuilds every input section whenever `details`, `neb`,
        `replica` or `phonons` changes, discarding whatever was entered first.
        """
        state = {name: getattr(self, name).value for name in self._STATE_WIDGETS}
        state["initial_pk"] = int(self.initial_row.pk.value or 0)
        state["last_pk"] = int(self.last_row.pk.value or 0)
        state["intermediate_pks"] = [int(r.pk.value or 0) for r in self.replica_rows]
        state["n_replica"] = int(self.n_replica.value)
        return state

    def _sync_state(self, _=None):
        if not self._updating_from_state:
            self.neb_state = self._current_state()

    @tr.observe("neb_state")
    def _observe_neb_state(self, _=None):
        state = dict(self.neb_state or {})
        # _sync_state writes this trait, so most changes are the form's own echo.
        # Restoring one would rebuild the rows and discard the row being edited.
        if not state or state == self._current_state():
            return
        # Restoring sets widget values, which fire the observers that write the
        # state back; the guard keeps a restore from overwriting itself.
        self._updating_from_state = True
        try:
            for name in self._STATE_WIDGETS:
                widget = getattr(self, name)
                widget.value = state.get(name, widget.value)
            self.initial_row.pk.value = int(state.get("initial_pk", 0) or 0)
            self.last_row.pk.value = int(state.get("last_pk", 0) or 0)
            self.replica_rows = [
                NebReplicaRow(self, "", pk=int(pk or 0))
                for pk in state.get("intermediate_pks", [])
            ]
            self._refresh_rows()
            # After the rows: they set the lower bound this is clamped to.
            self.n_replica.value = int(state.get("n_replica", self.n_replica.value))
        finally:
            self._updating_from_state = False
        self.update_replica_info()

    def traits_to_link(self):
        return [
            "structure_manager",
            "neb_state",
            "n_replica_trait",
            "nproc_replica_trait",
            "n_replica_per_group_trait",
        ]


class PhononsWidget(ipw.VBox):
    details = tr.Dict()
    n_replica_trait = tr.Int()
    nproc_replica_trait = tr.Int()

    def __init__(self):
        self.nproc_rep = ipw.HTML(
            description="# processors / rep",
            value="324",
            style={"description_width": "initial"},
            layout={"width": "240px"},
        )
        self.n_replica = ipw.Dropdown(
            description="# of replica",
            value=3,
            options=[1, 3],
            style={"description_width": "initial"},
            layout={"width": "240px"},
        )

        self.n_replica.observe(self.on_n_replica_change, "value")

        super().__init__(
            children=[
                self.nproc_rep,
                self.n_replica,
            ],
        )

    def return_dict(self):
        return {
            "phonons_params": {
                "nproc_rep": int(self.nproc_rep.value),
            }
        }

    @tr.observe("nproc_replica_trait")
    def _observe_nproc_replica_trait(self, _=None):
        self.nproc_rep.value = str(self.nproc_replica_trait)

    @tr.observe("details")
    def _observe_details(self, _=None):
        self.n_replica.value = 3
        three_times_natoms = self.details["numatoms"] * 3
        self.n_replica.options = set(
            reduce(
                list.__add__,
                (
                    [i, three_times_natoms // i]
                    for i in range(1, int(three_times_natoms**0.5) + 1)
                    if three_times_natoms % i == 0
                ),
            )
        )

    def on_n_replica_change(self, _=None):
        self.n_replica_trait = int(self.n_replica.value)

    def traits_to_link(self):
        return ["n_replica_trait", "nproc_replica_trait", "details"]


class UksSectionWidget(ipw.Accordion):
    details = tr.Dict()
    uks = tr.Bool()
    net_charge = tr.Int()

    def __init__(self, charge_visibility="visible", multiplicity_visibility="visible"):
        self.uks_toggle = ipw.Checkbox(
            value=False,
            description="UKS",
            tooltip="Activate UKS",
            style={"description_width": "initial"},
            layout={"width": "60px"},
        )
        tr.link((self, "uks"), (self.uks_toggle, "value"))

        # Spins
        class OneSpinWidget(stack.HorizontalItemWidget):
            def __init__(self):
                self.selection = ipw.Text(
                    description="Atoms indices:",
                    style={"description_width": "initial"},
                )
                self.starting_magnetization = ipw.IntText(
                    description="Magnetization value:",
                    style={"description_width": "initial"},
                )
                super().__init__(children=[self.selection, self.starting_magnetization])

        self.spins = stack.VerticalStackWidget(
            item_class=OneSpinWidget, add_button_text="Add spin set"
        )

        self.charge = ipw.IntText(
            value=0,
            description="Net charge:",
            style={"description_width": "initial"},
            layout={"width": "120px", "visibility": charge_visibility},
        )
        tr.link((self, "net_charge"), (self.charge, "value"))

        self.multiplicity = ipw.IntText(
            value=1,
            description="Multiplicity:",
            style={"description_width": "initial"},
            layout={"width": "140px", "visibility": multiplicity_visibility},
        )

        self.uks_box = [
            ipw.VBox(
                [
                    ipw.HBox(
                        [
                            self.uks_toggle,
                            self.charge,
                            self.multiplicity,
                        ]
                    ),
                    self.spins,
                ]
            )
        ]
        self.no_uks_box = [ipw.HBox([self.uks_toggle, self.charge])]

        super().__init__(selected_index=None)

        self.children = self.no_uks_box
        self.set_title(0, "Spin-polarized calculation")

    def return_dict(self):
        to_return = {
            "uks": self.uks,
            "charge": self.net_charge,
        }

        if self.uks:
            magnetization_per_site = np.zeros(self.details["numatoms"])
            for spinset in self.spins.items:
                atom_indices, is_valid = string_range_to_list(spinset.selection.value)
                if not is_valid:
                    raise ValueError(
                        f"Invalid spin atom indices: {spinset.selection.value!r}"
                    )
                if any(
                    atom_index < 0 or atom_index >= self.details["numatoms"]
                    for atom_index in atom_indices
                ):
                    raise ValueError(
                        "Spin atom indices must be between 1 and "
                        f"{self.details['numatoms']}."
                    )
                magnetization_per_site[atom_indices] = (
                    spinset.starting_magnetization.value
                )
            to_return.update(
                {
                    "multiplicity": self.multiplicity.value,
                    "magnetization_per_site": magnetization_per_site.astype(
                        np.int32
                    ).tolist(),
                }
            )
        return {"dft_params": to_return}

    @tr.observe("uks")
    def _observe_uks(self, value=None):
        self.children = self.uks_box if value["new"] else self.no_uks_box

    def traits_to_link(self):
        return ["details", "uks", "net_charge"]


class CellSectionWidget(ipw.Accordion):
    details = tr.Dict()
    do_cell_opt = tr.Bool()

    def __init__(self):
        self.cell_symmetry = ipw.Dropdown(
            description="Cell symmetry:",
            options=[
                "CUBIC",
                "HEXAGONL",
                "MONOCLINIC",
                "NONE",
                "ORTHORHOMBIC",
                "RHOMBOHEDRAL",
                "TETRAGONAL_AB",
                "TETRAGONAL_AC",
                "TETRAGONAL_BC",
                "TRICLINIC",
            ],
            value="ORTHORHOMBIC",
            style=STYLE,
        )

        self.cell_constraint = ipw.Dropdown(
            description="Cell constraints:",
            options=["XYZ", "NONE", "X", "XY", "XZ", "Y", "YZ", "Z"],
            value="NONE",
            style=STYLE,
        )

        self.cell_freedom = ipw.Dropdown(
            options=["FREE", "KEEP_SYMMETRY", "KEEP_ANGLES", "KEEP_SPACE_GROUP"],
            description="Cell freedom",
            value="KEEP_SYMMETRY",
            style=STYLE,
        )

        self.opt_cell = ipw.Checkbox(
            value=False,
            description="Optimize cell",
        )
        tr.link((self, "do_cell_opt"), (self.opt_cell, "value"))

        super().__init__(
            selected_index=None,
            children=[
                ipw.VBox(
                    [
                        self.cell_symmetry,
                        self.cell_freedom,
                        self.cell_constraint,
                        self.opt_cell,
                    ]
                )
            ],
        )
        self.set_title(0, "Cell optimization")

    def return_dict(self):
        sys_params = {"symmetry": self.cell_symmetry.value}
        if self.opt_cell.value:
            sys_params["cell_opt"] = ""
        if self.cell_constraint.value != "NONE":
            sys_params["cell_opt_constraint"] = self.cell_constraint.value
        if self.cell_freedom.value != "FREE":
            sys_params[self.cell_freedom.value.lower()] = ""

        return {"sys_params": sys_params}

    def traits_to_link(self):
        return ["details", "do_cell_opt"]


class DiagonalisationSmearingWidget(ipw.HBox):
    def __init__(self, **kwargs):
        self.enable_diagonalisation = ipw.Checkbox(
            value=False,
            description="Self-consistent diagonalisation",
            style={"description_width": "initial"},
            layout={"width": "240px"},
        )
        self.enable_diagonalisation.observe(
            self._observe_enable_diagonalisation, "value"
        )
        self.enable_diagonalisation.observe(self.enable_or_disable_widgets, "value")

        self.enable_smearing = ipw.ToggleButton(
            value=False,
            description="Enable Fermi-Dirac smearing",
            style={"description_width": "initial"},
            layout={"width": "450px"},
        )
        self.enable_smearing.observe(self.enable_or_disable_widgets, "value")

        self.smearing_temperature = ipw.FloatText(
            value=150.0,
            description="Temperature [K]",
            disabled=True,
            style={"description_width": "initial"},
            layout={"width": "200px"},
        )
        self.force_multiplicity = ipw.Checkbox(
            value=True, description="Force multiplicity", disabled=True
        )
        self.smearing_box = ipw.VBox(
            children=[
                self.enable_smearing,
                ipw.HBox(children=[self.smearing_temperature, self.force_multiplicity]),
            ]
        )

        super().__init__(
            children=[
                self.enable_diagonalisation,
            ],
            **kwargs,
        )

    def _observe_enable_diagonalisation(self, _=None):
        if self.enable_diagonalisation.value:
            self.children = [
                self.enable_diagonalisation,
                self.smearing_box,
            ]
        else:
            self.children = [self.enable_diagonalisation]

    def enable_or_disable_widgets(self, _=None):
        self.enable_smearing.disabled = not self.enable_diagonalisation.value
        self.smearing_temperature.disabled = not self.enable_smearing.value
        self.force_multiplicity.disabled = not self.enable_smearing.value

    @property
    def smearing_enabled(self):
        return self.enable_diagonalisation and self.enable_smearing.value


SECTIONS_TO_DISPLAY = {
    "None": [],
    "Wire": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
    ],
    "Bulk": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
        CellSectionWidget,
    ],
    "SlabXY": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
    ],
    "SlabYZ": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
    ],
    "SlabXZ": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
    ],
    "Molecule": [
        StructureInfoWidget,
        VdwSelectorWidget,
        UksSectionWidget,
        constraints.ConstraintsWidget,
    ],
    "Replica": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
        ReplicaWidget,
    ],
    "Neb": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
        NebWidget,
    ],
    "Phonons": [
        VdwSelectorWidget,
        UksSectionWidget,
        StructureInfoWidget,
        constraints.ConstraintsWidget,
        PhononsWidget,
    ],
}
