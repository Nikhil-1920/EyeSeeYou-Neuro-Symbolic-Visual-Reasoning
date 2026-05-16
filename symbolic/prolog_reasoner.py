# symbolic_module/prolog_engine.py
#
# Wrapper around SWI-Prolog via pyswip.
# Provides graceful fallback when SWI-Prolog is not installed.
#
# Install SWI-Prolog on macOS: brew install swi-prolog
# Install pyswip:               pip install pyswip

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Graceful import ───────────────────────────────────────────────────────────
try:
    from pyswip import Prolog
    PROLOG_AVAILABLE = True
except ImportError:
    PROLOG_AVAILABLE = False
    print(
        "[WARNING] pyswip not found. Symbolic reasoning disabled.\n"
        "  Install SWI-Prolog: brew install swi-prolog\n"
        "  Install pyswip:     pip install pyswip"
    )


class PrologReasoner:
    """
    Manages a SWI-Prolog instance and exposes query methods.
    Falls back gracefully if SWI-Prolog is not available.
    """

    def __init__(self):
        self.facts_loaded = False
        self._temp_file   = None

        if PROLOG_AVAILABLE:
            self.prolog = Prolog()
        else:
            self.prolog = None

    # ─────────────────────────────────────────────────────────────────────
    def load_knowledge_base(self, knowledge_base_str: str):
        """Load a Prolog program string into the engine."""
        if not PROLOG_AVAILABLE:
            print("[INFO] Prolog not available — skipping knowledge base load.")
            self.facts_loaded = False
            return

        self._clear_knowledge_base()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pl", dir=".", delete=False
        ) as tmp:
            tmp.write(knowledge_base_str)
            self._temp_file = tmp.name

        try:
            self.prolog.consult(self._temp_file)
            self.facts_loaded = True
            n = knowledge_base_str.count(".")
            print(f"[Prolog] Loaded knowledge base with {n} statements.")
        except Exception as e:
            print(f"[Prolog] Error loading knowledge base: {e}")
            self.facts_loaded = False
        finally:
            try:
                os.unlink(self._temp_file)
                self._temp_file = None
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────────────────
    def _clear_knowledge_base(self):
        """Retract all dynamic facts from the current Prolog session."""
        if not PROLOG_AVAILABLE or self.prolog is None:
            return

        predicates = [
            "object", "position", "bottom_position", "distance",
            "color", "shape", "material", "size",
            "left_of", "right_of", "in_front_of", "behind", "close_to",
            "larger_than", "smaller_than", "largest", "smallest",
            "leftmost", "rightmost", "frontmost", "backmost",
            "same", "same_color", "same_shape", "same_material", "same_size",
            "between", "surrounding", "occludes", "visible_without",
            "count_close_objects",
        ]

        for pred in predicates:
            for arity in range(1, 5):
                template = f"{pred}({'_,' * (arity - 1)}_)"
                try:
                    list(self.prolog.query(f"retractall({template})"))
                except Exception:
                    pass   # predicate may not exist yet — that's fine

        self.facts_loaded = False

    # ─────────────────────────────────────────────────────────────────────
    def query(self, query_str: str):
        """Run a Prolog query and return a list of solution dicts."""
        if not PROLOG_AVAILABLE or self.prolog is None:
            return []
        if not self.facts_loaded:
            print("[Prolog] Warning: no knowledge base loaded.")
        try:
            return list(self.prolog.query(query_str))
        except Exception as e:
            print(f"[Prolog] Query error: {query_str!r}  →  {e}")
            return []

    def count_solutions(self, query_str: str) -> int:
        return len(self.query(query_str))

    # ─────────────────────────────────────────────────────────────────────
    def answer_question(self, question_type: str, params: dict):
        """High-level Q&A dispatcher."""
        if not PROLOG_AVAILABLE:
            return "Symbolic reasoning unavailable (SWI-Prolog not installed)."
        if not self.facts_loaded:
            return "No scene data loaded. Please analyse an image first."

        if question_type == "count":
            return self._count(params)
        elif question_type == "exist":
            return self._exist(params)
        elif question_type == "query_attribute":
            return self._query_attribute(params)
        elif question_type == "chain_reasoning":
            return self._chain_reasoning(params)
        elif question_type == "between":
            return self._between(params)
        else:
            return f"Unknown question type: {question_type!r}"

    # ── Private helpers ───────────────────────────────────────────────────
    def _build_object_constraints(self, params, var="X", prefix=""):
        """Build Prolog constraint strings for an object variable."""
        constraints = []
        for attr in ("color", "shape", "material", "size"):
            key = f"{prefix}{attr}"
            if key in params:
                constraints.append(f"{attr}({var}, {params[key]})")
        return constraints

    def _spatial_constraints(self, params, var="X"):
        """Add spatial relation constraints for a subject variable.

        Builds:  relation(var, Y), object(Y), color(Y, c), shape(Y, s), ...
        """
        constraints = []
        if "relation" not in params:
            return constraints

        rel = params["relation"]
        # Constraints on the reference object Y
        ref_parts = ["object(Y)"]
        for attr in ("color", "shape", "material", "size"):
            key = f"rel_{attr}"
            if key in params:
                ref_parts.append(f"{attr}(Y, {params[key]})")

        constraints.append(f"{rel}({var}, Y)")
        constraints.extend(ref_parts)
        return constraints


    def _count(self, params):
        parts = ["object(X)"]
        parts += self._build_object_constraints(params)
        parts += self._spatial_constraints(params)
        q = ", ".join(parts)
        print(f"[Prolog] count query: {q}")
        return self.count_solutions(q)

    def _exist(self, params):
        parts = ["object(X)"]
        parts += self._build_object_constraints(params)
        parts += self._spatial_constraints(params)
        q = ", ".join(parts)
        print(f"[Prolog] exist query: {q}")
        return self.count_solutions(q) > 0

    def _query_attribute(self, params):
        attr = params.get("attribute", "color")

        # ── Superlative path: e.g. 'leftmost(X), color(X, Value)' ────────
        if "superlative" in params:
            sup   = params["superlative"]
            q     = f"{sup}(X), {attr}(X, Value)"
            print(f"[Prolog] superlative attr query: {q}")
            results = self.query(q)
            return [r["Value"] for r in results] if results else None

        # ── Standard attribute query ───────────────────────────────────────
        parts = [f"object(X)", f"{attr}(X, Value)"]

        for a in ("color", "shape", "material", "size"):
            if a != attr and a in params:
                parts.append(f"{a}(X, {params[a]})")

        parts += self._spatial_constraints(params)
        q = ", ".join(parts)
        print(f"[Prolog] attr query: {q}")
        results = self.query(q)
        return [r["Value"] for r in results] if results else None


    def _chain_reasoning(self, params):
        if "steps" not in params or not params["steps"]:
            return "No reasoning steps provided."

        target_attr = params.get("target_attribute", "color")
        steps       = params["steps"]

        # Find initial objects matching the last reference
        last_step   = steps[-1]
        constraints = ["object(X)"] + [
            f"{a}(X, {v})"
            for a, v in last_step.get("object", {}).items()
        ]
        results = self.query(", ".join(constraints))
        if not results:
            return "No objects found matching the reference."

        filtered = [r["X"] for r in results]

        # Walk backward through relations
        for step in reversed(steps[:-1]):
            relation = step.get("relation")
            new_obj_constraints = [
                f"{a}(Y, {v})" for a, v in step.get("object", {}).items()
            ]
            new_filtered = []
            for prev in filtered:
                rel_q = f"object(Y), {relation}(Y, {prev})"
                if new_obj_constraints:
                    rel_q += ", " + ", ".join(new_obj_constraints)
                new_filtered.extend(r["Y"] for r in self.query(rel_q))
            filtered = new_filtered
            if not filtered:
                return "No objects found in the reasoning chain."

        if not filtered:
            return "No objects matched all criteria."

        final_obj  = filtered[0]
        attr_res   = self.query(f"{target_attr}({final_obj}, Value)")
        return attr_res[0]["Value"] if attr_res else f"Could not determine {target_attr}."

    def _between(self, params):
        c1 = ["object(X)"] + self._build_object_constraints(params, "X", "ref1_")
        c2 = ["object(Z)"] + self._build_object_constraints(params, "Z", "ref2_")
        q  = ", ".join(c1) + ", " + ", ".join(c2) + ", between(Y, X, Z), object(Y)"
        print(f"[Prolog] between query: {q}")
        return self.count_solutions(q)
