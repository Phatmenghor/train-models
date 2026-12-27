import builtins
import symtable
from pathlib import Path

from desktop import i18n, workflow


def test_workflow_uses_no_undefined_name():
    def unresolved(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and not hasattr(workflow, symbol.get_name()) \
                    and not hasattr(builtins, symbol.get_name()):
                yield symbol.get_name()
        for child in table.get_children():
            yield from unresolved(child)

    source = Path(workflow.__file__).read_text(encoding="utf-8")
    assert set(unresolved(symtable.symtable(source, "workflow.py", "exec"))) == set()


def test_ai_edited_count_is_translated():
    assert "6" in i18n.tr("lines_ai_edited", count=6)
