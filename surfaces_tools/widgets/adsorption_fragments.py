"""Physical fragment editor for the CP2K adsorption energy form."""

from html import escape

import ipywidgets as ipw
import traitlets
from aiida.common.links import validate_link_label
from aiida_nanotech_empa.utils.fragment_partition import adsorption_fragment_charges

from surfaces_tools.utils.atom_indices import string_range_to_list
from .fragments import Fragment, FragmentList


class AdsorptionFragmentList(FragmentList):
    validation_error = traitlets.Unicode("Select a structure.")

    def __init__(self):
        super().__init__()
        self._atom_count = 0
        self.feedback = ipw.HTML()
        self.children += (self.feedback,)
        self.observe(self._watch_rows, names="fragments")
        self._validate()

    def set_structure_size(self, size):
        self._atom_count = size
        rows = []
        if size:
            reference = Fragment(indices=f"1..{size}", name="all")
            reference.name.disabled = True
            reference.indices.disabled = True
            reference.delete_button.disabled = True
            rows.append(reference)
        self.fragments = rows

    def fragment_inputs(self):
        if not self._atom_count:
            raise ValueError("Select a structure.")
        indices = {}
        charges = {}
        for row in self.fragments:
            name = row.name.value
            if not name.strip():
                raise ValueError("Enter a name for each fragment.")
            if name in indices:
                raise ValueError(f"Fragment name '{name}' is used twice.")
            try:
                validate_link_label(f"fragments__{name}")
            except ValueError as exc:
                raise ValueError(f"Invalid fragment name '{name}': {exc}.") from exc
            sites, valid = string_range_to_list(row.indices.value)
            if not valid:
                raise ValueError(
                    f"Invalid atom indices in fragment '{name}'. Use a list such as 1 3..4."
                )
            indices[name] = sites
            charges[name] = row.charge.value
        return indices, adsorption_fragment_charges(self._atom_count, indices, charges)

    def _watch_rows(self, change):
        previous, current = set(change["old"]), set(change["new"])
        for row in previous - current:
            for control in (row.name, row.indices, row.charge):
                control.unobserve(self._validate, names="value")
        for row in current - previous:
            for control in (row.name, row.indices, row.charge):
                control.observe(self._validate, names="value")
        self._validate()

    def _validate(self, _=None):
        try:
            self.fragment_inputs()
        except ValueError as exc:
            self.validation_error = str(exc)
        else:
            self.validation_error = ""
        self.feedback.value = escape(self.validation_error)
