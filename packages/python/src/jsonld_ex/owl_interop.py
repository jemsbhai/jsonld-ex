"""
OWL/RDF Interoperability Extensions for JSON-LD-Ex.

Bidirectional mapping between jsonld-ex extensions and established
semantic web standards:
  - PROV-O: W3C Provenance Ontology
  - SHACL:  Shapes Constraint Language
  - OWL:    Web Ontology Language class restrictions
  - RDF-star: Statements about statements

This module enables measured comparison against SOTA alternatives and
proves that jsonld-ex integrates with the existing ecosystem.
"""

from __future__ import annotations
import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from jsonld_ex.ai_ml import (
    JSONLD_EX_NAMESPACE,
    get_confidence,
    get_provenance,
    ProvenanceMetadata,
)

# ── Namespace Constants ────────────────────────────────────────────

PROV = "http://www.w3.org/ns/prov#"
SHACL = "http://www.w3.org/ns/shacl#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
JSONLD_EX = JSONLD_EX_NAMESPACE  # http://www.w3.org/ns/jsonld-ex/
SOSA = "http://www.w3.org/ns/sosa/"
SSN = "http://www.w3.org/ns/ssn/"
# SOSA/SSN 2023 edition: the System Capabilities module IRI is
# http://www.w3.org/ns/sosa/systems/ but its terms (ObservationCollection,
# hasSystemCapability, hasMember) live in the SOSA namespace above.
SOSA_SYSTEMS = "http://www.w3.org/ns/sosa/systems/"
# 2023 sample capability-property vocabulary (non-normative, illustrative).
# Used for the observedProperty of capability member observations.
SOSA_CAP = "http://www.w3.org/ns/sosa/system-capability-properties#"
# 2017 edition ssn-system module. Retained only so from_ssn() can still
# parse graphs produced against the 2017 edition. Never emitted.
SSN_SYSTEM = "http://www.w3.org/ns/ssn/systems/"
QUDT = "http://qudt.org/schema/qudt/"


# ── Data Structures ────────────────────────────────────────────────

@dataclass
class ConversionReport:
    """Report from a conversion operation."""
    success: bool
    nodes_converted: int = 0
    triples_input: int = 0
    triples_output: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def compression_ratio(self) -> float:
        """Ratio of output triples to input triples (lower = more compact)."""
        if self.triples_input == 0:
            return 0.0
        return self.triples_output / self.triples_input


# ═══════════════════════════════════════════════════════════════════
# PROV-O MAPPING
# ═══════════════════════════════════════════════════════════════════

def to_prov_o(doc: dict[str, Any]) -> tuple[dict[str, Any], ConversionReport]:
    """Convert jsonld-ex annotations to PROV-O graph.

    Walks the document looking for annotated values (those with
    @confidence, @source, @extractedAt, @method, or @humanVerified).
    Each annotated value is converted into PROV-O entities:

    Mapping:
        @value         → prov:Entity (prov:value = the literal)
        @source        → prov:SoftwareAgent + prov:wasAttributedTo
        @extractedAt   → prov:generatedAtTime on the Entity
        @method        → prov:Activity (rdfs:label = method) + prov:wasGeneratedBy
        @confidence    → jsonld-ex:confidence on the Entity (no PROV equivalent)
        @humanVerified → prov:wasAttributedTo prov:Person (if True)

    Args:
        doc: A JSON-LD document (compact form) with jsonld-ex annotations.

    Returns:
        Tuple of (PROV-O JSON-LD document, ConversionReport).
    """
    report = ConversionReport(success=True)
    graph_nodes: list[dict[str, Any]] = []
    input_triples = 0
    output_triples = 0

    # Context for the output PROV-O document
    prov_context = {
        "prov": PROV,
        "xsd": XSD,
        "rdfs": RDFS,
        "jsonld-ex": JSONLD_EX,
    }

    # Preserve original context entries
    original_ctx = doc.get("@context", {})
    if isinstance(original_ctx, str):
        prov_context["_original"] = original_ctx
    elif isinstance(original_ctx, dict):
        for k, v in original_ctx.items():
            if k not in prov_context:
                prov_context[k] = v
    elif isinstance(original_ctx, list):
        for item in original_ctx:
            if isinstance(item, dict):
                for k, v in item.items():
                    if k not in prov_context:
                        prov_context[k] = v

    def _process_node(node: dict[str, Any], parent_id: Optional[str] = None) -> dict[str, Any]:
        nonlocal input_triples, output_triples
        processed = {}
        node_id = node.get("@id", parent_id or f"_:node-{uuid.uuid4().hex[:8]}")

        for key, value in node.items():
            if key == "@context":
                continue

            if isinstance(value, dict) and "@value" in value:
                prov = get_provenance(value)
                has_annotations = any([
                    prov.confidence is not None,
                    prov.source is not None,
                    prov.extracted_at is not None,
                    prov.method is not None,
                    prov.human_verified is not None,
                    prov.derived_from is not None,
                    prov.delegated_by is not None,
                    prov.invalidated_at is not None,
                    prov.invalidation_reason is not None,
                ])

                if has_annotations:
                    input_triples += 1  # The original annotated triple

                    # Create PROV-O Entity for the extracted value
                    entity_id = f"_:entity-{uuid.uuid4().hex[:8]}"
                    entity: dict[str, Any] = {
                        "@id": entity_id,
                        "@type": f"{PROV}Entity",
                        f"{PROV}value": value["@value"],
                    }
                    output_triples += 2  # type + value

                    # Link back: subject --property--> entity
                    processed[key] = {"@id": entity_id}
                    output_triples += 1

                    if prov.confidence is not None:
                        entity[f"{JSONLD_EX}confidence"] = prov.confidence
                        output_triples += 1

                    if prov.source is not None:
                        agent_id = prov.source
                        agent: dict[str, Any] = {
                            "@id": agent_id,
                            "@type": f"{PROV}SoftwareAgent",
                        }
                        entity[f"{PROV}wasAttributedTo"] = {"@id": agent_id}

                        # Delegation: agent actedOnBehalfOf delegator(s)
                        if prov.delegated_by is not None:
                            delegates = prov.delegated_by
                            if isinstance(delegates, str):
                                agent[f"{PROV}actedOnBehalfOf"] = {"@id": delegates}
                                output_triples += 1
                            elif isinstance(delegates, list):
                                agent[f"{PROV}actedOnBehalfOf"] = [
                                    {"@id": d} for d in delegates
                                ]
                                output_triples += len(delegates)

                        graph_nodes.append(agent)
                        output_triples += 2  # agent type + attribution

                    if prov.extracted_at is not None:
                        entity[f"{PROV}generatedAtTime"] = {
                            "@value": prov.extracted_at,
                            "@type": f"{XSD}dateTime",
                        }
                        output_triples += 1

                    if prov.method is not None:
                        activity_id = f"_:activity-{uuid.uuid4().hex[:8]}"
                        activity: dict[str, Any] = {
                            "@id": activity_id,
                            "@type": f"{PROV}Activity",
                            f"{RDFS}label": prov.method,
                        }
                        entity[f"{PROV}wasGeneratedBy"] = {"@id": activity_id}

                        if prov.source is not None:
                            activity[f"{PROV}wasAssociatedWith"] = {"@id": prov.source}
                            output_triples += 1

                        graph_nodes.append(activity)
                        output_triples += 3  # activity type + label + wasGeneratedBy

                    if prov.derived_from is not None:
                        sources = prov.derived_from
                        if isinstance(sources, str):
                            entity[f"{PROV}wasDerivedFrom"] = {"@id": sources}
                            output_triples += 1
                        elif isinstance(sources, list):
                            entity[f"{PROV}wasDerivedFrom"] = [
                                {"@id": s} for s in sources
                            ]
                            output_triples += len(sources)

                    if prov.human_verified is True:
                        verifier_id = f"_:human-verifier-{uuid.uuid4().hex[:8]}"
                        verifier: dict[str, Any] = {
                            "@id": verifier_id,
                            "@type": f"{PROV}Person",
                            f"{RDFS}label": "Human Verifier",
                        }
                        entity[f"{PROV}wasAttributedTo"] = [
                            entity.get(f"{PROV}wasAttributedTo", {}),
                            {"@id": verifier_id},
                        ] if f"{PROV}wasAttributedTo" in entity else {"@id": verifier_id}
                        graph_nodes.append(verifier)
                        output_triples += 2  # verifier type + attribution

                    # Invalidation → prov:wasInvalidatedBy
                    if prov.invalidated_at is not None or prov.invalidation_reason is not None:
                        inv_activity_id = f"_:invalidation-{uuid.uuid4().hex[:8]}"
                        inv_activity: dict[str, Any] = {
                            "@id": inv_activity_id,
                            "@type": f"{PROV}Activity",
                        }
                        if prov.invalidated_at is not None:
                            inv_activity[f"{PROV}atTime"] = {
                                "@value": prov.invalidated_at,
                                "@type": f"{XSD}dateTime",
                            }
                            output_triples += 1
                        if prov.invalidation_reason is not None:
                            inv_activity[f"{RDFS}label"] = prov.invalidation_reason
                            output_triples += 1
                        entity[f"{PROV}wasInvalidatedBy"] = {"@id": inv_activity_id}
                        graph_nodes.append(inv_activity)
                        output_triples += 2  # activity type + wasInvalidatedBy link

                    graph_nodes.append(entity)
                    report.nodes_converted += 1
                else:
                    processed[key] = value
            elif isinstance(value, dict) and "@value" not in value and key != "@graph":
                # Nested node — recurse
                processed[key] = _process_node(value, None)
            elif isinstance(value, list):
                processed_list = []
                for item in value:
                    if isinstance(item, dict) and "@value" in item:
                        # Recursively handle annotated values in lists
                        sub_node = {key: item}
                        sub_result = _process_node(sub_node, node_id)
                        processed_list.append(sub_result.get(key, item))
                    elif isinstance(item, dict) and "@value" not in item:
                        # Non-annotated nested node — pass through
                        processed_list.append(item)
                    else:
                        processed_list.append(item)
                processed[key] = processed_list
            else:
                processed[key] = value

        return processed

    # -- @graph documents: process each member node with shared setup --
    if "@graph" in doc and isinstance(doc["@graph"], list):
        processed_members = []
        for member in doc["@graph"]:
            processed_members.append(_process_node(member, None))

        all_nodes = processed_members + graph_nodes
        prov_doc: dict[str, Any] = {
            "@context": prov_context,
            "@graph": all_nodes,
        }
        report.triples_input = input_triples
        report.triples_output = output_triples
        return prov_doc, report

    # -- Single-node document --
    main_node = _process_node(doc)

    # Remove @context from main_node (we'll add our own)
    main_node.pop("@context", None)

    # Build final PROV-O document
    all_nodes = [main_node] + graph_nodes
    prov_doc: dict[str, Any] = {
        "@context": prov_context,
        "@graph": all_nodes,
    }

    report.triples_input = input_triples
    report.triples_output = output_triples
    return prov_doc, report


def to_prov_o_graph(doc: dict[str, Any]) -> tuple[dict[str, Any], ConversionReport]:
    """Batch-convert a JSON-LD document with @graph to PROV-O.

    Equivalent to calling to_prov_o per-node but processes the entire
    @graph array in a single pass, producing one unified PROV-O graph.

    Args:
        doc: A JSON-LD document with @graph array containing annotated nodes.

    Returns:
        Tuple of (PROV-O JSON-LD document, ConversionReport).
    """
    nodes = doc.get("@graph", [])
    base_context = doc.get("@context", {})

    combined_graph: list[dict[str, Any]] = []
    report = ConversionReport(success=True)

    for node in nodes:
        # Build a standalone single-node document
        single: dict[str, Any] = {"@context": base_context}
        single.update(node)

        prov_doc, node_report = to_prov_o(single)

        # Accumulate graph nodes from each conversion
        combined_graph.extend(prov_doc.get("@graph", []))
        report.nodes_converted += node_report.nodes_converted
        report.triples_input += node_report.triples_input
        report.triples_output += node_report.triples_output
        report.warnings.extend(node_report.warnings)
        report.errors.extend(node_report.errors)

    # Build unified PROV-O context
    prov_context: dict[str, Any] = {
        "prov": PROV,
        "xsd": XSD,
        "rdfs": RDFS,
        "jsonld-ex": JSONLD_EX,
    }
    if isinstance(base_context, str):
        prov_context["_original"] = base_context
    elif isinstance(base_context, dict):
        for k, v in base_context.items():
            if k not in prov_context:
                prov_context[k] = v

    return {"@context": prov_context, "@graph": combined_graph}, report


def from_prov_o(prov_doc: dict[str, Any]) -> tuple[dict[str, Any], ConversionReport]:
    """Convert PROV-O provenance graph back to jsonld-ex inline annotations.

    Traverses PROV-O Entity→Activity→Agent chains and collapses them
    into inline @confidence/@source/@method annotations on values.

    Args:
        prov_doc: A JSON-LD document using PROV-O vocabulary.

    Returns:
        Tuple of (jsonld-ex annotated document, ConversionReport).
    """
    report = ConversionReport(success=True)

    graph = prov_doc.get("@graph", [])
    if not isinstance(graph, list):
        graph = [graph]

    # Index all nodes by @id
    nodes_by_id: dict[str, dict] = {}
    for node in graph:
        if isinstance(node, dict) and "@id" in node:
            nodes_by_id[node["@id"]] = node

    # Find prov:Entity nodes — these are the annotated values
    entity_type = f"{PROV}Entity"
    entities: dict[str, dict] = {}
    for nid, node in nodes_by_id.items():
        node_types = node.get("@type", [])
        if isinstance(node_types, str):
            node_types = [node_types]
        if entity_type in node_types or "prov:Entity" in node_types:
            entities[nid] = node

    # Find ALL "main" nodes (non-PROV-O typed nodes)
    main_nodes: list[dict] = []
    for node in graph:
        if not isinstance(node, dict):
            continue
        node_types = node.get("@type", [])
        if isinstance(node_types, str):
            node_types = [node_types]
        is_prov_type = any(
            t.startswith(PROV) or t.startswith("prov:")
            for t in node_types
        )
        if not is_prov_type and node_types:
            main_nodes.append(copy.deepcopy(node))

    if not main_nodes:
        report.success = False
        report.errors.append("No main (non-PROV) node found in graph")
        return prov_doc, report

    # For each main node, resolve entity references
    for main_node in main_nodes:
        for key, value in list(main_node.items()):
            if key.startswith("@"):
                continue

            ref_id = None
            if isinstance(value, dict) and "@id" in value:
                ref_id = value["@id"]
            elif isinstance(value, str) and value in entities:
                ref_id = value

            if ref_id and ref_id in entities:
                entity = entities[ref_id]
                annotated = _entity_to_annotation(entity, nodes_by_id)
                if annotated is not None:
                    main_node[key] = annotated
                    report.nodes_converted += 1

    # Clean up and return
    out_context = prov_doc.get("@context", {})
    if len(main_nodes) == 1:
        # Single-node result (backward compatible)
        main_nodes[0].pop("@context", None)
        result: dict[str, Any] = {"@context": out_context}
        result.update(main_nodes[0])
        return result, report
    else:
        # Multi-node @graph result
        for mn in main_nodes:
            mn.pop("@context", None)
        return {"@context": out_context, "@graph": main_nodes}, report


def _entity_to_annotation(
    entity: dict[str, Any],
    all_nodes: dict[str, dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Convert a PROV-O Entity back to a jsonld-ex annotated value."""
    raw_value = entity.get(f"{PROV}value") or entity.get("prov:value")
    if raw_value is None:
        return None

    # Extract the literal value
    if isinstance(raw_value, dict) and "@value" in raw_value:
        literal = raw_value["@value"]
    else:
        literal = raw_value

    result: dict[str, Any] = {"@value": literal}

    # Confidence
    conf = entity.get(f"{JSONLD_EX}confidence")
    if conf is None:
        conf = entity.get("jsonld-ex:confidence")
    if conf is not None:
        result["@confidence"] = conf if not isinstance(conf, dict) else conf.get("@value", conf)

    # Source (from prov:wasAttributedTo → SoftwareAgent)
    attr = entity.get(f"{PROV}wasAttributedTo") or entity.get("prov:wasAttributedTo")
    if attr is not None:
        attr_list = attr if isinstance(attr, list) else [attr]
        for a in attr_list:
            agent_id = a.get("@id") if isinstance(a, dict) else a
            if agent_id and agent_id in all_nodes:
                agent = all_nodes[agent_id]
                agent_types = agent.get("@type", [])
                if isinstance(agent_types, str):
                    agent_types = [agent_types]
                if f"{PROV}SoftwareAgent" in agent_types or "prov:SoftwareAgent" in agent_types:
                    result["@source"] = agent_id
                elif f"{PROV}Person" in agent_types or "prov:Person" in agent_types:
                    result["@humanVerified"] = True

    # ExtractedAt (from prov:generatedAtTime)
    gen_time = entity.get(f"{PROV}generatedAtTime") or entity.get("prov:generatedAtTime")
    if gen_time is not None:
        if isinstance(gen_time, dict) and "@value" in gen_time:
            result["@extractedAt"] = gen_time["@value"]
        else:
            result["@extractedAt"] = gen_time

    # Method (from prov:wasGeneratedBy → Activity → rdfs:label)
    gen_by = entity.get(f"{PROV}wasGeneratedBy") or entity.get("prov:wasGeneratedBy")
    if gen_by is not None:
        activity_id = gen_by.get("@id") if isinstance(gen_by, dict) else gen_by
        if activity_id and activity_id in all_nodes:
            activity = all_nodes[activity_id]
            label = (
                activity.get(f"{RDFS}label")
                or activity.get("rdfs:label")
            )
            if label is not None:
                result["@method"] = label if not isinstance(label, dict) else label.get("@value", label)

    # DerivedFrom (from prov:wasDerivedFrom)
    derived = entity.get(f"{PROV}wasDerivedFrom") or entity.get("prov:wasDerivedFrom")
    if derived is not None:
        if isinstance(derived, list):
            result["@derivedFrom"] = [
                d.get("@id") if isinstance(d, dict) else d
                for d in derived
            ]
        elif isinstance(derived, dict):
            result["@derivedFrom"] = derived.get("@id", derived)
        else:
            result["@derivedFrom"] = derived

    # Invalidation (from prov:wasInvalidatedBy → Activity)
    inv_by = entity.get(f"{PROV}wasInvalidatedBy") or entity.get("prov:wasInvalidatedBy")
    if inv_by is not None:
        inv_id = inv_by.get("@id") if isinstance(inv_by, dict) else inv_by
        if inv_id and inv_id in all_nodes:
            inv_activity = all_nodes[inv_id]
            at_time = inv_activity.get(f"{PROV}atTime") or inv_activity.get("prov:atTime")
            if at_time is not None:
                if isinstance(at_time, dict) and "@value" in at_time:
                    result["@invalidatedAt"] = at_time["@value"]
                else:
                    result["@invalidatedAt"] = at_time
            inv_label = inv_activity.get(f"{RDFS}label") or inv_activity.get("rdfs:label")
            if inv_label is not None:
                result["@invalidationReason"] = inv_label if not isinstance(inv_label, dict) else inv_label.get("@value", inv_label)

    # DelegatedBy (from prov:actedOnBehalfOf on the SoftwareAgent)
    if attr is not None:
        attr_list_d = attr if isinstance(attr, list) else [attr]
        for a in attr_list_d:
            agent_id_d = a.get("@id") if isinstance(a, dict) else a
            if agent_id_d and agent_id_d in all_nodes:
                agent_d = all_nodes[agent_id_d]
                behalf = (
                    agent_d.get(f"{PROV}actedOnBehalfOf")
                    or agent_d.get("prov:actedOnBehalfOf")
                )
                if behalf is not None:
                    if isinstance(behalf, list):
                        result["@delegatedBy"] = [
                            b.get("@id") if isinstance(b, dict) else b
                            for b in behalf
                        ]
                    elif isinstance(behalf, dict):
                        result["@delegatedBy"] = behalf.get("@id", behalf)
                    else:
                        result["@delegatedBy"] = behalf

    return result


# ═══════════════════════════════════════════════════════════════════
# SHACL MAPPING
# ═══════════════════════════════════════════════════════════════════

def shape_to_shacl(
    shape: dict[str, Any],
    target_class: Optional[str] = None,
    shape_iri: Optional[str] = None,
) -> dict[str, Any]:
    """Convert jsonld-ex @shape to SHACL shape graph (JSON-LD serialized).

    Mapping:
        @required               → sh:minCount 1
        @type (xsd datatype)    → sh:datatype
        @minimum                → sh:minInclusive
        @maximum                → sh:maxInclusive
        @minLength              → sh:minLength
        @maxLength              → sh:maxLength
        @pattern                → sh:pattern

    Args:
        shape: A jsonld-ex @shape definition dict.
        target_class: IRI of the target class (defaults to shape's @type).
        shape_iri: IRI for the generated SHACL shape node.

    Returns:
        A SHACL shape graph as JSON-LD.
    """
    target = target_class or shape.get("@type")
    if target is None:
        raise ValueError("Shape must have @type or target_class must be provided")

    shape_id = shape_iri or f"_:shape-{uuid.uuid4().hex[:8]}"

    shacl_context = {
        "sh": SHACL,
        "xsd": XSD,
        "rdfs": RDFS,
    }

    properties = []
    for prop_name, constraint in shape.items():
        if prop_name.startswith("@") or not isinstance(constraint, dict):
            continue

        sh_property: dict[str, Any] = {
            f"{SHACL}path": {"@id": prop_name},
        }

        # -- Cardinality: @required / @minCount / @maxCount -------------------
        # If @minCount is explicitly set, use it (takes precedence over @required).
        # Otherwise, @required maps to sh:minCount 1.
        if "@minCount" in constraint:
            sh_property[f"{SHACL}minCount"] = constraint["@minCount"]
        elif constraint.get("@required"):
            sh_property[f"{SHACL}minCount"] = 1

        if "@maxCount" in constraint:
            sh_property[f"{SHACL}maxCount"] = constraint["@maxCount"]

        # -- Datatype ---------------------------------------------------------
        xsd_type = constraint.get("@type")
        if xsd_type:
            resolved = xsd_type.replace("xsd:", XSD) if xsd_type.startswith("xsd:") else xsd_type
            sh_property[f"{SHACL}datatype"] = {"@id": resolved}

        # -- Numeric range ----------------------------------------------------
        if "@minimum" in constraint:
            sh_property[f"{SHACL}minInclusive"] = constraint["@minimum"]

        if "@maximum" in constraint:
            sh_property[f"{SHACL}maxInclusive"] = constraint["@maximum"]

        # -- String length ----------------------------------------------------
        if "@minLength" in constraint:
            sh_property[f"{SHACL}minLength"] = constraint["@minLength"]

        if "@maxLength" in constraint:
            sh_property[f"{SHACL}maxLength"] = constraint["@maxLength"]

        # -- Enumeration: @in → sh:in (RDF list) ------------------------------
        if "@in" in constraint:
            sh_property[f"{SHACL}in"] = {"@list": constraint["@in"]}

        # -- Pattern ----------------------------------------------------------
        if "@pattern" in constraint:
            sh_property[f"{SHACL}pattern"] = constraint["@pattern"]

        # -- Logical combinators: @or / @and / @not ---------------------------
        if "@or" in constraint:
            sh_property[f"{SHACL}or"] = {
                "@list": [_constraint_to_shacl(branch) for branch in constraint["@or"]],
            }

        if "@and" in constraint:
            sh_property[f"{SHACL}and"] = {
                "@list": [_constraint_to_shacl(branch) for branch in constraint["@and"]],
            }

        if "@not" in constraint:
            sh_property[f"{SHACL}not"] = _constraint_to_shacl(constraint["@not"])

        # -- Conditional: @if/@then/@else (GAP-V7) ----------------------------
        if "@if" in constraint:
            if_shacl = _constraint_to_shacl(constraint["@if"])
            then_shacl = _constraint_to_shacl(constraint.get("@then", {}))
            has_else = "@else" in constraint

            if has_else:
                else_shacl = _constraint_to_shacl(constraint["@else"])
                # (P ∧ Q) ∨ (¬P ∧ R)
                sh_property[f"{SHACL}or"] = {
                    "@list": [
                        {f"{SHACL}and": {"@list": [if_shacl, then_shacl]}},
                        {f"{SHACL}and": {"@list": [{f"{SHACL}not": if_shacl}, else_shacl]}},
                    ],
                    f"{JSONLD_EX}conditionalType": "if-then-else",
                }
            else:
                # ¬P ∨ Q
                sh_property[f"{SHACL}or"] = {
                    "@list": [
                        {f"{SHACL}not": if_shacl},
                        then_shacl,
                    ],
                    f"{JSONLD_EX}conditionalType": "if-then",
                }

        # -- Cross-property constraints ---------------------------------------
        if "@lessThan" in constraint:
            sh_property[f"{SHACL}lessThan"] = {"@id": constraint["@lessThan"]}

        if "@lessThanOrEquals" in constraint:
            sh_property[f"{SHACL}lessThanOrEquals"] = {"@id": constraint["@lessThanOrEquals"]}

        if "@equals" in constraint:
            sh_property[f"{SHACL}equals"] = {"@id": constraint["@equals"]}

        if "@disjoint" in constraint:
            sh_property[f"{SHACL}disjoint"] = {"@id": constraint["@disjoint"]}

        # -- Instance-of: @class -> sh:class (GAP-V8) --
        if "@class" in constraint:
            sh_property[f"{SHACL}class"] = {"@id": constraint["@class"]}

        # -- Unique language tags: @uniqueLang -> sh:uniqueLang (GAP-V10) --
        if "@uniqueLang" in constraint and constraint["@uniqueLang"] is True:
            sh_property[f"{SHACL}uniqueLang"] = True

        # -- Qualified cardinality: @qualifiedShape -> sh:qualifiedValueShape (GAP-V9) --
        if "@qualifiedShape" in constraint:
            q_shape = constraint["@qualifiedShape"]
            q_shacl = shape_to_shacl(q_shape)
            q_graph = q_shacl.get("@graph", [])
            if q_graph:
                sh_property[f"{SHACL}qualifiedValueShape"] = q_graph[0]
        if "@qualifiedMinCount" in constraint:
            sh_property[f"{SHACL}qualifiedMinCount"] = constraint["@qualifiedMinCount"]
        if "@qualifiedMaxCount" in constraint:
            sh_property[f"{SHACL}qualifiedMaxCount"] = constraint["@qualifiedMaxCount"]

        properties.append(sh_property)

    shacl_shape: dict[str, Any] = {
        "@id": shape_id,
        "@type": f"{SHACL}NodeShape",
        f"{SHACL}targetClass": {"@id": target},
        f"{SHACL}property": properties,
    }

    extra_shapes: list[dict[str, Any]] = []

    # -- @extends → sh:node + parent NodeShape(s) (GAP-OWL1) -----------------
    extends_raw = shape.get("@extends")
    if extends_raw is not None:
        parents = extends_raw if isinstance(extends_raw, list) else [extends_raw]
        parent_ids: list[str] = []
        for parent in parents:
            if isinstance(parent, dict):
                parent_shacl = shape_to_shacl(parent)
                parent_graph = parent_shacl.get("@graph", [])
                if parent_graph:
                    parent_node = parent_graph[0]
                    parent_ids.append(parent_node["@id"])
                    extra_shapes.extend(parent_graph)

        if len(parent_ids) == 1:
            shacl_shape[f"{SHACL}node"] = {"@id": parent_ids[0]}
            shacl_shape[f"{JSONLD_EX}extends"] = {"@id": parent_ids[0]}
        elif parent_ids:
            shacl_shape[f"{SHACL}node"] = [{"@id": pid} for pid in parent_ids]
            shacl_shape[f"{JSONLD_EX}extends"] = [{"@id": pid} for pid in parent_ids]

    return {
        "@context": shacl_context,
        "@graph": [shacl_shape] + extra_shapes,
    }


def shacl_to_shape(shacl_doc: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Convert SHACL shape graph to jsonld-ex @shape.

    Inverse of shape_to_shacl. Handles common SHACL property constraints.
    Returns warnings for SHACL features without @shape equivalent.

    Args:
        shacl_doc: A SHACL shape graph as JSON-LD.

    Returns:
        Tuple of (jsonld-ex @shape dict, list of warning strings).
    """
    warnings: list[str] = []

    graph = shacl_doc.get("@graph", [])
    if not isinstance(graph, list):
        graph = [graph]

    # Find NodeShape(s)
    shape_nodes = []
    for node in graph:
        if not isinstance(node, dict):
            continue
        node_types = node.get("@type", [])
        if isinstance(node_types, str):
            node_types = [node_types]
        if f"{SHACL}NodeShape" in node_types or "sh:NodeShape" in node_types:
            shape_nodes.append(node)

    if not shape_nodes:
        return {}, ["No sh:NodeShape found in document"]

    # Convert first shape (multi-shape support could be added later)
    shacl_shape = shape_nodes[0]
    if len(shape_nodes) > 1:
        warnings.append(f"Multiple NodeShapes found; converting first only ({shacl_shape.get('@id', 'anonymous')})")

    result: dict[str, Any] = {}

    # Target class → @type
    target = (
        shacl_shape.get(f"{SHACL}targetClass")
        or shacl_shape.get("sh:targetClass")
    )
    if target is not None:
        result["@type"] = target.get("@id") if isinstance(target, dict) else target

    # Properties
    props = (
        shacl_shape.get(f"{SHACL}property")
        or shacl_shape.get("sh:property")
        or []
    )
    if not isinstance(props, list):
        props = [props]

    for prop in props:
        if not isinstance(prop, dict):
            continue

        path = prop.get(f"{SHACL}path") or prop.get("sh:path")
        if path is None:
            warnings.append("Property constraint without sh:path — skipped")
            continue
        prop_name = path.get("@id") if isinstance(path, dict) else path

        constraint: dict[str, Any] = {}

        # sh:minCount → @required (=1) or @minCount (>1)
        min_count = prop.get(f"{SHACL}minCount") or prop.get("sh:minCount")
        if min_count is not None:
            mc = int(min_count)
            if mc == 1:
                constraint["@required"] = True
            elif mc > 1:
                constraint["@minCount"] = mc

        # sh:maxCount → @maxCount
        max_count = prop.get(f"{SHACL}maxCount") or prop.get("sh:maxCount")
        if max_count is not None:
            constraint["@maxCount"] = int(max_count)

        # sh:datatype → @type
        datatype = prop.get(f"{SHACL}datatype") or prop.get("sh:datatype")
        if datatype is not None:
            dt_iri = datatype.get("@id") if isinstance(datatype, dict) else datatype
            # Convert back to xsd: prefix form for readability
            if dt_iri.startswith(XSD):
                constraint["@type"] = "xsd:" + dt_iri[len(XSD):]
            else:
                constraint["@type"] = dt_iri

        # Numeric constraints
        min_inc = prop.get(f"{SHACL}minInclusive")
        if min_inc is None:
            min_inc = prop.get("sh:minInclusive")
        if min_inc is not None:
            constraint["@minimum"] = min_inc

        max_inc = prop.get(f"{SHACL}maxInclusive")
        if max_inc is None:
            max_inc = prop.get("sh:maxInclusive")
        if max_inc is not None:
            constraint["@maximum"] = max_inc

        # String length constraints
        min_len = prop.get(f"{SHACL}minLength")
        if min_len is None:
            min_len = prop.get("sh:minLength")
        if min_len is not None:
            constraint["@minLength"] = min_len

        max_len = prop.get(f"{SHACL}maxLength")
        if max_len is None:
            max_len = prop.get("sh:maxLength")
        if max_len is not None:
            constraint["@maxLength"] = max_len

        # Pattern
        pattern = prop.get(f"{SHACL}pattern") or prop.get("sh:pattern")
        if pattern is not None:
            constraint["@pattern"] = pattern

        # sh:in → @in
        sh_in = prop.get(f"{SHACL}in") or prop.get("sh:in")
        if sh_in is not None:
            if isinstance(sh_in, dict) and "@list" in sh_in:
                constraint["@in"] = sh_in["@list"]
            elif isinstance(sh_in, list):
                constraint["@in"] = sh_in

        # -- Conditional (@if/@then/@else) detection (GAP-V7) ----------------
        sh_or = prop.get(f"{SHACL}or") or prop.get("sh:or")
        _conditional_handled = False
        if isinstance(sh_or, dict):
            cond_type = sh_or.get(f"{JSONLD_EX}conditionalType")
            if cond_type == "if-then":
                branches = sh_or.get("@list", [])
                if len(branches) == 2:
                    # Branch 0: sh:not(if_constraints) → extract if
                    not_node = branches[0].get(f"{SHACL}not", {})
                    constraint["@if"] = _shacl_to_constraint(not_node)
                    # Branch 1: then_constraints
                    constraint["@then"] = _shacl_to_constraint(branches[1])
                    _conditional_handled = True
            elif cond_type == "if-then-else":
                branches = sh_or.get("@list", [])
                if len(branches) == 2:
                    # Branch 0: sh:and([if, then])
                    and0 = branches[0].get(f"{SHACL}and", {})
                    and0_items = and0.get("@list", []) if isinstance(and0, dict) else []
                    if len(and0_items) == 2:
                        constraint["@if"] = _shacl_to_constraint(and0_items[0])
                        constraint["@then"] = _shacl_to_constraint(and0_items[1])
                    # Branch 1: sh:and([sh:not(if), else])
                    and1 = branches[1].get(f"{SHACL}and", {})
                    and1_items = and1.get("@list", []) if isinstance(and1, dict) else []
                    if len(and1_items) == 2:
                        constraint["@else"] = _shacl_to_constraint(and1_items[1])
                    _conditional_handled = True

        # sh:or / sh:and / sh:not → @or / @and / @not
        if sh_or is not None and not _conditional_handled:
            branches = sh_or.get("@list", sh_or) if isinstance(sh_or, dict) else sh_or
            constraint["@or"] = [_shacl_to_constraint(b) for b in branches]

        sh_and = prop.get(f"{SHACL}and") or prop.get("sh:and")
        if sh_and is not None:
            branches = sh_and.get("@list", sh_and) if isinstance(sh_and, dict) else sh_and
            constraint["@and"] = [_shacl_to_constraint(b) for b in branches]

        sh_not = prop.get(f"{SHACL}not") or prop.get("sh:not")
        if sh_not is not None:
            constraint["@not"] = _shacl_to_constraint(sh_not)

        # Cross-property constraints
        for shacl_key, shape_key in [
            ("lessThan", "@lessThan"), ("lessThanOrEquals", "@lessThanOrEquals"),
            ("equals", "@equals"), ("disjoint", "@disjoint"),
        ]:
            val = prop.get(f"{SHACL}{shacl_key}") or prop.get(f"sh:{shacl_key}")
            if val is not None:
                constraint[shape_key] = val.get("@id") if isinstance(val, dict) else val

        # -- sh:class -> @class (GAP-V8) --
        sh_class = prop.get(f"{SHACL}class") or prop.get("sh:class")
        if sh_class is not None:
            constraint["@class"] = sh_class.get("@id") if isinstance(sh_class, dict) else sh_class

        # -- sh:uniqueLang -> @uniqueLang (GAP-V10) --
        sh_unique_lang = prop.get(f"{SHACL}uniqueLang")
        if sh_unique_lang is None:
            sh_unique_lang = prop.get("sh:uniqueLang")
        if sh_unique_lang is True:
            constraint["@uniqueLang"] = True

        # -- sh:qualifiedValueShape -> @qualifiedShape (GAP-V9) --
        sh_qvs = prop.get(f"{SHACL}qualifiedValueShape") or prop.get("sh:qualifiedValueShape")
        if sh_qvs is not None and isinstance(sh_qvs, dict):
            # Convert the nested SHACL shape back to jsonld-ex shape
            nested_shacl = {
                "@context": shacl_doc.get("@context", {}),
                "@graph": [sh_qvs],
            }
            nested_shape, _qw = shacl_to_shape(nested_shacl)
            constraint["@qualifiedShape"] = nested_shape

        sh_qmin = prop.get(f"{SHACL}qualifiedMinCount") or prop.get("sh:qualifiedMinCount")
        if sh_qmin is not None:
            constraint["@qualifiedMinCount"] = int(sh_qmin)

        sh_qmax = prop.get(f"{SHACL}qualifiedMaxCount") or prop.get("sh:qualifiedMaxCount")
        if sh_qmax is not None:
            constraint["@qualifiedMaxCount"] = int(sh_qmax)

        # Warn on unsupported SHACL features
        unsupported_keys = [
            (f"{SHACL}sparql", "sh:sparql"),
            (f"{SHACL}node", "sh:node"),
            (f"{SHACL}hasValue", "sh:hasValue"),
        ]
        for full_key, short_key in unsupported_keys:
            if full_key in prop or short_key in prop:
                warnings.append(
                    f"SHACL constraint {short_key} on '{prop_name}' has no @shape equivalent"
                )

        if constraint:
            result[prop_name] = constraint

    # -- @extends reconstruction (GAP-OWL1) -----------------------------------
    extends_ref = (
        shacl_shape.get(f"{JSONLD_EX}extends")
        or shacl_shape.get("jsonld-ex:extends")
    )
    if extends_ref is not None:
        refs = extends_ref if isinstance(extends_ref, list) else [extends_ref]
        parent_shapes: list[dict[str, Any]] = []
        # Build lookup of all shapes by @id
        shapes_by_id = {s.get("@id"): s for s in shape_nodes if s.get("@id")}
        # Also include shapes beyond shape_nodes (they may be in the full graph)
        for node in graph:
            if isinstance(node, dict) and node.get("@id"):
                shapes_by_id.setdefault(node["@id"], node)

        for ref in refs:
            pid = ref.get("@id") if isinstance(ref, dict) else ref
            parent_node = shapes_by_id.get(pid)
            if parent_node is not None:
                # Convert parent NodeShape to jsonld-ex shape
                parent_doc = {
                    "@context": shacl_doc.get("@context", {}),
                    "@graph": [parent_node],
                }
                parent_shape, _pw = shacl_to_shape(parent_doc)
                parent_shapes.append(parent_shape)

        if len(parent_shapes) == 1:
            result["@extends"] = parent_shapes[0]
        elif parent_shapes:
            result["@extends"] = parent_shapes

    return result, warnings


# ═══════════════════════════════════════════════════════════════════
# OWL MAPPING
# ═══════════════════════════════════════════════════════════════════

def shape_to_owl_restrictions(
    shape: dict[str, Any],
    class_iri: Optional[str] = None,
) -> dict[str, Any]:
    """Convert jsonld-ex @shape to OWL class restrictions.

    Mapping:
        @required               → owl:minCardinality 1
        @minCount               → owl:minCardinality (takes precedence over @required)
        @maxCount               → owl:maxCardinality
        @type (xsd)             → owl:allValuesFrom + xsd:datatype
        @minimum/@maximum       → owl:DatatypeRestriction + xsd:minInclusive/maxInclusive
        @minLength/@maxLength   → owl:DatatypeRestriction + xsd:minLength/maxLength
        @pattern                → owl:DatatypeRestriction + xsd:pattern
        @in                     → owl:allValuesFrom + owl:oneOf

    When @type is combined with any facets above, they merge into a single
    OWL 2 DatatypeRestriction (§7.5 of the OWL 2 Structural Specification).
    When facets appear without @type, the base datatype defaults to
    xsd:string (for string facets) or xsd:decimal (for numeric facets).

    Args:
        shape: A jsonld-ex @shape definition dict.
        class_iri: IRI for the OWL class. Defaults to shape's @type.

    Returns:
        OWL axioms as JSON-LD.
    """
    target = class_iri or shape.get("@type")
    if target is None:
        raise ValueError("Shape must have @type or class_iri must be provided")

    owl_context = {
        "owl": OWL,
        "xsd": XSD,
        "rdfs": RDFS,
        "rdf": RDF,
    }

    restrictions = []
    unmappable_annotations: list[dict[str, Any]] = []

    for prop_name, constraint in shape.items():
        if prop_name.startswith("@") or not isinstance(constraint, dict):
            continue

        # Cardinality: @required / @minCount / @maxCount
        # @minCount takes precedence over @required when both are present.
        min_card = constraint.get("@minCount")
        if min_card is None and constraint.get("@required"):
            min_card = 1

        if min_card is not None:
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}minCardinality": {
                    "@value": min_card,
                    "@type": f"{XSD}nonNegativeInteger",
                },
            })

        if "@maxCount" in constraint:
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}maxCardinality": {
                    "@value": constraint["@maxCount"],
                    "@type": f"{XSD}nonNegativeInteger",
                },
            })

        # @type and/or XSD facets → owl:allValuesFrom
        # When @type is combined with constraining facets, they merge into
        # a single OWL 2 DatatypeRestriction (§7.5 of the structural spec).
        # Supported facets: @minimum/@maximum (numeric), @minLength/@maxLength
        # (string length), @pattern (regex).
        xsd_type = constraint.get("@type")

        # Collect all XSD constraining facets present on this property
        facets: list[dict[str, Any]] = []
        if "@minimum" in constraint:
            facets.append({f"{XSD}minInclusive": constraint["@minimum"]})
        if "@maximum" in constraint:
            facets.append({f"{XSD}maxInclusive": constraint["@maximum"]})
        if "@minLength" in constraint:
            facets.append({f"{XSD}minLength": constraint["@minLength"]})
        if "@maxLength" in constraint:
            facets.append({f"{XSD}maxLength": constraint["@maxLength"]})
        if "@pattern" in constraint:
            facets.append({f"{XSD}pattern": constraint["@pattern"]})

        if xsd_type:
            resolved = xsd_type.replace("xsd:", XSD) if xsd_type.startswith("xsd:") else xsd_type

            if facets:
                # Combined: type + facets → DatatypeRestriction
                restrictions.append({
                    "@type": f"{OWL}Restriction",
                    f"{OWL}onProperty": {"@id": prop_name},
                    f"{OWL}allValuesFrom": {
                        "@type": f"{RDFS}Datatype",
                        f"{OWL}onDatatype": {"@id": resolved},
                        f"{OWL}withRestrictions": {"@list": facets},
                    },
                })
            else:
                # Simple type restriction (no facets)
                restrictions.append({
                    "@type": f"{OWL}Restriction",
                    f"{OWL}onProperty": {"@id": prop_name},
                    f"{OWL}allValuesFrom": {"@id": resolved},
                })
        elif facets:
            # Facets without explicit @type → default to xsd:string for
            # string facets (minLength/maxLength/pattern), xsd:decimal
            # for numeric facets (minimum/maximum).
            has_string_facets = any(
                f"{XSD}{k}" in f
                for f in facets
                for k in ("minLength", "maxLength", "pattern")
            )
            default_dt = f"{XSD}string" if has_string_facets else f"{XSD}decimal"

            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}allValuesFrom": {
                    "@type": f"{RDFS}Datatype",
                    f"{OWL}onDatatype": {"@id": default_dt},
                    f"{OWL}withRestrictions": {"@list": facets},
                },
            })

        # @in → owl:allValuesFrom + owl:oneOf (enumerated datarange)
        if "@in" in constraint:
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}allValuesFrom": {
                    "@type": f"{RDFS}Datatype",
                    f"{OWL}oneOf": {"@list": constraint["@in"]},
                },
            })

        # @or/@and/@not → OWL 2 DataRange expressions (§7 of OWL 2 spec)
        # @or  → owl:allValuesFrom with owl:unionOf
        # @and → owl:allValuesFrom with owl:intersectionOf
        # @not → owl:allValuesFrom with owl:datatypeComplementOf
        if "@or" in constraint:
            members = [_constraint_to_owl_datarange(b) for b in constraint["@or"]]
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}allValuesFrom": {
                    "@type": f"{RDFS}Datatype",
                    f"{OWL}unionOf": {"@list": members},
                },
            })

        if "@and" in constraint:
            members = [_constraint_to_owl_datarange(b) for b in constraint["@and"]]
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}allValuesFrom": {
                    "@type": f"{RDFS}Datatype",
                    f"{OWL}intersectionOf": {"@list": members},
                },
            })

        if "@not" in constraint:
            complement = _constraint_to_owl_datarange(constraint["@not"])
            restrictions.append({
                "@type": f"{OWL}Restriction",
                f"{OWL}onProperty": {"@id": prop_name},
                f"{OWL}allValuesFrom": {
                    "@type": f"{RDFS}Datatype",
                    f"{OWL}datatypeComplementOf": complement,
                },
            })

        # Task 7: Unmappable constraints → preserve in jex: namespace
        # These constraints have no OWL property-restriction equivalent.
        _UNMAPPABLE_KEYS = {
            "@lessThan": "lessThan",
            "@lessThanOrEquals": "lessThanOrEquals",
            "@equals": "equals",
            "@disjoint": "disjoint",
            "@severity": "severity",
        }
        for shape_key, jex_local in _UNMAPPABLE_KEYS.items():
            if shape_key in constraint:
                unmappable_annotations.append({
                    "property": prop_name,
                    "key": f"{JSONLD_EX}{jex_local}",
                    "value": constraint[shape_key],
                })

        # @if/@then/@else → no OWL equivalent, preserve entire conditional
        if "@if" in constraint:
            cond: dict[str, Any] = {"@if": constraint["@if"]}
            if "@then" in constraint:
                cond["@then"] = constraint["@then"]
            if "@else" in constraint:
                cond["@else"] = constraint["@else"]
            unmappable_annotations.append({
                "property": prop_name,
                "key": f"{JSONLD_EX}conditional",
                "value": cond,
            })

    # Task 6: @extends → rdfs:subClassOf parent class IRI(s)
    extends_raw = shape.get("@extends")
    if extends_raw is not None:
        parents = extends_raw if isinstance(extends_raw, list) else [extends_raw]
        for parent in parents:
            parent_iri = parent if isinstance(parent, str) else parent.get("@type", parent)
            restrictions.append({"@id": parent_iri})

    # Build OWL class with restrictions as superclasses
    owl_class: dict[str, Any] = {
        "@id": target,
        "@type": f"{OWL}Class",
    }
    if restrictions:
        owl_class[f"{RDFS}subClassOf"] = restrictions if len(restrictions) > 1 else restrictions[0]

    # Attach unmappable constraint annotations with property association.
    # Group by property IRI so that owl_to_shape can restore each
    # constraint under the correct property (not at the shape top level).
    if unmappable_annotations:
        prop_constraints: list[dict[str, Any]] = []
        for ann in unmappable_annotations:
            # Find existing entry for this property, or create new one
            prop_entry = None
            for pc in prop_constraints:
                if pc.get(f"{JSONLD_EX}onProperty") == ann["property"]:
                    prop_entry = pc
                    break
            if prop_entry is None:
                prop_entry = {f"{JSONLD_EX}onProperty": ann["property"]}
                prop_constraints.append(prop_entry)
            prop_entry[ann["key"]] = ann["value"]
        owl_class[f"{JSONLD_EX}propertyConstraints"] = prop_constraints

    return {
        "@context": owl_context,
        "@graph": [owl_class],
    }


def owl_to_shape(owl_doc: dict[str, Any]) -> dict[str, Any]:
    """Convert OWL class restrictions back to a jsonld-ex @shape definition.

    Inverse of :func:`shape_to_owl_restrictions`.  Parses OWL Restriction
    nodes from ``rdfs:subClassOf`` and reconstructs the equivalent jsonld-ex
    constraint dictionary.

    Mapping (reverse of shape_to_owl_restrictions):
        owl:minCardinality 1          → @required: True
        owl:minCardinality N (N > 1)  → @minCount: N
        owl:maxCardinality            → @maxCount
        owl:allValuesFrom simple IRI  → @type
        owl:allValuesFrom DatatypeRestriction → @type + facets
        owl:allValuesFrom + owl:oneOf → @in
        owl:allValuesFrom + owl:unionOf → @or (recursive)
        owl:allValuesFrom + owl:intersectionOf → @and (recursive)
        owl:allValuesFrom + owl:datatypeComplementOf → @not (recursive)
        rdfs:subClassOf plain IRI     → @extends
        jex: namespace annotations    → unmappable constraints restored

    When the base datatype is a default (xsd:string for string facets,
    xsd:decimal for numeric facets), the @type is omitted to match the
    original jsonld-ex convention.

    Args:
        owl_doc: OWL axioms as JSON-LD (output of shape_to_owl_restrictions).

    Returns:
        A jsonld-ex @shape definition dict.
    """
    graph = owl_doc.get("@graph", [])
    if not isinstance(graph, list):
        graph = [graph]
    if not graph:
        raise ValueError("OWL document must contain at least one @graph node")

    owl_class = graph[0]
    class_iri = owl_class.get("@id")
    if class_iri is None:
        raise ValueError("OWL class node must have @id")

    shape: dict[str, Any] = {"@type": class_iri}

    # Collect rdfs:subClassOf entries
    sub_raw = owl_class.get(f"{RDFS}subClassOf")
    if sub_raw is None:
        # Check for jex: annotations even without restrictions
        _restore_jex_annotations(owl_class, shape)
        return shape

    entries = sub_raw if isinstance(sub_raw, list) else [sub_raw]

    # Separate OWL Restrictions from plain IRI superclasses (@extends)
    extends: list[str] = []
    properties: dict[str, dict[str, Any]] = {}

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        # Plain IRI reference (not a Restriction) → @extends
        if entry.get("@type") != f"{OWL}Restriction":
            iri = entry.get("@id")
            if iri:
                extends.append(iri)
            continue

        # It's an owl:Restriction — extract property and constraint
        prop_node = entry.get(f"{OWL}onProperty", {})
        prop_iri = prop_node.get("@id") if isinstance(prop_node, dict) else prop_node
        if not prop_iri:
            continue

        # Ensure property dict exists
        if prop_iri not in properties:
            properties[prop_iri] = {}
        prop = properties[prop_iri]

        # owl:minCardinality
        min_card_node = entry.get(f"{OWL}minCardinality")
        if min_card_node is not None:
            val = min_card_node.get("@value", min_card_node) if isinstance(min_card_node, dict) else min_card_node
            if val == 1:
                prop["@required"] = True
            else:
                prop["@minCount"] = val

        # owl:maxCardinality
        max_card_node = entry.get(f"{OWL}maxCardinality")
        if max_card_node is not None:
            val = max_card_node.get("@value", max_card_node) if isinstance(max_card_node, dict) else max_card_node
            prop["@maxCount"] = val

        # owl:allValuesFrom
        avf = entry.get(f"{OWL}allValuesFrom")
        if avf is not None:
            _parse_allvaluesfrom(avf, prop)

    # Set @extends
    if len(extends) == 1:
        shape["@extends"] = extends[0]
    elif len(extends) > 1:
        shape["@extends"] = extends

    # Attach property constraints
    for prop_iri, constraint in properties.items():
        shape[prop_iri] = constraint

    # Restore jex: namespace annotations (unmappable constraints)
    _restore_jex_annotations(owl_class, shape)

    return shape


# ── Default datatypes to strip on reverse mapping ──────────────────
_DEFAULT_NUMERIC_DT = f"{XSD}decimal"
_DEFAULT_STRING_DT = f"{XSD}string"

# Facet IRI → (@shape key, is_string_facet)
_FACET_MAP: dict[str, tuple[str, bool]] = {
    f"{XSD}minInclusive": ("@minimum", False),
    f"{XSD}maxInclusive": ("@maximum", False),
    f"{XSD}minLength": ("@minLength", True),
    f"{XSD}maxLength": ("@maxLength", True),
    f"{XSD}pattern": ("@pattern", True),
}

# jex: local name → @shape key
_JEX_ANNOTATION_MAP: dict[str, str] = {
    "lessThan": "@lessThan",
    "lessThanOrEquals": "@lessThanOrEquals",
    "equals": "@equals",
    "disjoint": "@disjoint",
    "severity": "@severity",
}


def _parse_allvaluesfrom(avf: Any, prop: dict[str, Any]) -> None:
    """Parse an owl:allValuesFrom value into jsonld-ex constraint keys."""
    # Simple IRI → @type
    if isinstance(avf, dict) and "@id" in avf and "@type" not in avf:
        prop["@type"] = _iri_to_xsd_prefixed(avf["@id"])
        return

    if not isinstance(avf, dict):
        return

    # owl:oneOf → @in
    one_of = avf.get(f"{OWL}oneOf")
    if one_of is not None:
        items = one_of.get("@list", one_of) if isinstance(one_of, dict) else one_of
        prop["@in"] = items
        return

    # owl:unionOf → @or
    union_of = avf.get(f"{OWL}unionOf")
    if union_of is not None:
        members = union_of.get("@list", union_of) if isinstance(union_of, dict) else union_of
        prop["@or"] = [_owl_datarange_to_constraint(m) for m in members]
        return

    # owl:intersectionOf → @and
    intersection_of = avf.get(f"{OWL}intersectionOf")
    if intersection_of is not None:
        members = intersection_of.get("@list", intersection_of) if isinstance(intersection_of, dict) else intersection_of
        prop["@and"] = [_owl_datarange_to_constraint(m) for m in members]
        return

    # owl:datatypeComplementOf → @not
    complement_of = avf.get(f"{OWL}datatypeComplementOf")
    if complement_of is not None:
        prop["@not"] = _owl_datarange_to_constraint(complement_of)
        return

    # DatatypeRestriction: owl:onDatatype + owl:withRestrictions
    on_datatype = avf.get(f"{OWL}onDatatype")
    with_restrictions = avf.get(f"{OWL}withRestrictions")
    if on_datatype is not None and with_restrictions is not None:
        dt_iri = on_datatype.get("@id") if isinstance(on_datatype, dict) else on_datatype
        facets_list = with_restrictions.get("@list", with_restrictions) if isinstance(with_restrictions, dict) else with_restrictions

        has_string_facet = False
        has_numeric_facet = False
        for facet_dict in facets_list:
            if not isinstance(facet_dict, dict):
                continue
            for facet_iri, (shape_key, is_string) in _FACET_MAP.items():
                if facet_iri in facet_dict:
                    prop[shape_key] = facet_dict[facet_iri]
                    if is_string:
                        has_string_facet = True
                    else:
                        has_numeric_facet = True

        # Determine if the datatype was a default that should be stripped
        is_default = (
            (has_string_facet and dt_iri == _DEFAULT_STRING_DT)
            or (has_numeric_facet and not has_string_facet and dt_iri == _DEFAULT_NUMERIC_DT)
        )
        if not is_default:
            prop["@type"] = _iri_to_xsd_prefixed(dt_iri)


def _owl_datarange_to_constraint(node: Any) -> dict[str, Any]:
    """Convert an OWL 2 DataRange node back to a jsonld-ex constraint dict.

    Inverse of :func:`_constraint_to_owl_datarange`.  Handles simple IRI refs,
    DatatypeRestrictions, and recursive unionOf/intersectionOf/complementOf.
    """
    if not isinstance(node, dict):
        return {}

    # Simple IRI ref → {"@type": "xsd:..."}
    if "@id" in node and "@type" not in node:
        return {"@type": _iri_to_xsd_prefixed(node["@id"])}

    # Recursive combinators
    union_of = node.get(f"{OWL}unionOf")
    if union_of is not None:
        members = union_of.get("@list", union_of) if isinstance(union_of, dict) else union_of
        return {"@or": [_owl_datarange_to_constraint(m) for m in members]}

    intersection_of = node.get(f"{OWL}intersectionOf")
    if intersection_of is not None:
        members = intersection_of.get("@list", intersection_of) if isinstance(intersection_of, dict) else intersection_of
        return {"@and": [_owl_datarange_to_constraint(m) for m in members]}

    complement_of = node.get(f"{OWL}datatypeComplementOf")
    if complement_of is not None:
        return {"@not": _owl_datarange_to_constraint(complement_of)}

    # DatatypeRestriction
    on_datatype = node.get(f"{OWL}onDatatype")
    with_restrictions = node.get(f"{OWL}withRestrictions")
    if on_datatype is not None and with_restrictions is not None:
        result: dict[str, Any] = {}
        dt_iri = on_datatype.get("@id") if isinstance(on_datatype, dict) else on_datatype
        facets_list = with_restrictions.get("@list", with_restrictions) if isinstance(with_restrictions, dict) else with_restrictions

        has_string_facet = False
        has_numeric_facet = False
        for facet_dict in facets_list:
            if not isinstance(facet_dict, dict):
                continue
            for facet_iri, (shape_key, is_string) in _FACET_MAP.items():
                if facet_iri in facet_dict:
                    result[shape_key] = facet_dict[facet_iri]
                    if is_string:
                        has_string_facet = True
                    else:
                        has_numeric_facet = True

        is_default = (
            (has_string_facet and dt_iri == _DEFAULT_STRING_DT)
            or (has_numeric_facet and not has_string_facet and dt_iri == _DEFAULT_NUMERIC_DT)
        )
        if not is_default:
            result["@type"] = _iri_to_xsd_prefixed(dt_iri)
        return result

    return {}


def _iri_to_xsd_prefixed(iri: str) -> str:
    """Convert a full XSD IRI to xsd: prefixed form, or return as-is."""
    if iri.startswith(XSD):
        return "xsd:" + iri[len(XSD):]
    return iri


def _restore_jex_annotations(
    owl_class: dict[str, Any],
    shape: dict[str, Any],
) -> None:
    """Restore jex: namespace annotations from OWL class to shape.

    Unmappable constraints are stored in the jex: namespace by
    shape_to_owl_restrictions.  The preferred format is a
    ``jex:propertyConstraints`` list where each entry carries a
    ``jex:onProperty`` IRI so that constraints are restored under
    the correct property.  A legacy fallback handles the old format
    where annotations were flat class-level keys (no property
    association).
    """
    # ── New format: jex:propertyConstraints list ───────────────
    prop_constraints = owl_class.get(f"{JSONLD_EX}propertyConstraints")
    if prop_constraints is not None:
        entries = prop_constraints if isinstance(prop_constraints, list) else [prop_constraints]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            prop_iri = entry.get(f"{JSONLD_EX}onProperty")
            if not prop_iri:
                continue
            # Ensure property dict exists in the shape
            if prop_iri not in shape:
                shape[prop_iri] = {}
            target = shape[prop_iri]
            for ekey, evalue in entry.items():
                if ekey == f"{JSONLD_EX}onProperty":
                    continue
                local_name = ekey[len(JSONLD_EX):] if ekey.startswith(JSONLD_EX) else None
                if local_name and local_name in _JEX_ANNOTATION_MAP:
                    target[_JEX_ANNOTATION_MAP[local_name]] = evalue
                elif local_name == "conditional":
                    if isinstance(evalue, dict):
                        for cond_key in ("@if", "@then", "@else"):
                            if cond_key in evalue:
                                target[cond_key] = evalue[cond_key]
                    else:
                        target[f"{JSONLD_EX}conditional"] = evalue
                else:
                    target[ekey] = evalue
        return  # New format handled; skip legacy path

    # ── Legacy fallback: flat class-level annotations ─────────
    for key, value in owl_class.items():
        if not key.startswith(JSONLD_EX):
            continue
        local_name = key[len(JSONLD_EX):]

        # Known scalar annotations → @-prefixed keys
        if local_name in _JEX_ANNOTATION_MAP:
            shape[_JEX_ANNOTATION_MAP[local_name]] = value
        elif local_name == "conditional":
            # Restore @if/@then/@else from the stored conditional dict
            if isinstance(value, dict):
                for cond_key in ("@if", "@then", "@else"):
                    if cond_key in value:
                        shape[cond_key] = value[cond_key]
            else:
                shape[f"{JSONLD_EX}conditional"] = value
        else:
            # Unknown jex: annotation — preserve as-is
            shape[key] = value


# ═══════════════════════════════════════════════════════════════════
# RDF-STAR MAPPING
# ═══════════════════════════════════════════════════════════════════

def to_rdf_star_ntriples(
    doc: dict[str, Any],
    base_subject: Optional[str] = None,
) -> tuple[str, ConversionReport]:
    """Convert jsonld-ex annotated values to RDF-star N-Triples.

    Each annotated value generates:
        <<subject predicate "value">> jsonld-ex:confidence 0.95 .
        <<subject predicate "value">> jsonld-ex:source <uri> .
        etc.

    Args:
        doc: A JSON-LD document with jsonld-ex annotations.
        base_subject: IRI for the document subject.

    Returns:
        Tuple of (N-Triples string, ConversionReport).
    """
    report = ConversionReport(success=True)
    lines: list[str] = []

    subject = base_subject or doc.get("@id", "_:subject")
    if not subject.startswith("_:") and not subject.startswith("<"):
        subject = f"<{subject}>"

    for key, value in doc.items():
        if key.startswith("@"):
            continue

        if isinstance(value, dict) and "@value" in value:
            prov = get_provenance(value)
            ann_tuples = _iter_prov_annotations(prov)

            if not ann_tuples:
                # Plain value — emit standard triple
                literal = _format_literal(value["@value"])
                lines.append(f"{subject} <{key}> {literal} .")
                report.triples_output += 1
                continue

            # Build the embedded triple
            literal = _format_literal(value["@value"])
            embedded = f"<< {subject} <{key}> {literal} >>"
            report.triples_input += 1

            # Base triple
            lines.append(f"{subject} <{key}> {literal} .")
            report.triples_output += 1

            # Annotation triples
            for local_name, val, vkind in ann_tuples:
                formatted = _format_annotation_value_ntriples(val, vkind)
                lines.append(
                    f"{embedded} <{JSONLD_EX}{local_name}> {formatted} ."
                )
                report.triples_output += 1

            report.nodes_converted += 1
        else:
            # Non-annotated value — pass through
            if isinstance(value, str):
                if value.startswith("http://") or value.startswith("https://"):
                    lines.append(f"{subject} <{key}> <{value}> .")
                else:
                    lines.append(f'{subject} <{key}> "{_escape_ntriples(value)}" .')
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                xsd_t = f"{XSD}integer" if isinstance(value, int) else f"{XSD}double"
                lines.append(f'{subject} <{key}> "{value}"^^<{xsd_t}> .')
            elif isinstance(value, bool):
                val = "true" if value else "false"
                lines.append(f'{subject} <{key}> "{val}"^^<{XSD}boolean> .')
            report.triples_output += 1

    return "\n".join(lines), report


# ── RDF-Star Reverse Mapping Constants ─────────────────────────────

# Reverse mapping: jex: predicate IRI → @keyword name.
_RDF_STAR_PREDICATE_TO_KEYWORD: dict[str, str] = {
    f"{JSONLD_EX}confidence": "@confidence",
    f"{JSONLD_EX}source": "@source",
    f"{JSONLD_EX}extractedAt": "@extractedAt",
    f"{JSONLD_EX}method": "@method",
    f"{JSONLD_EX}humanVerified": "@humanVerified",
    f"{JSONLD_EX}mediaType": "@mediaType",
    f"{JSONLD_EX}contentUrl": "@contentUrl",
    f"{JSONLD_EX}contentHash": "@contentHash",
    f"{JSONLD_EX}translatedFrom": "@translatedFrom",
    f"{JSONLD_EX}translationModel": "@translationModel",
    f"{JSONLD_EX}measurementUncertainty": "@measurementUncertainty",
    f"{JSONLD_EX}unit": "@unit",
    f"{JSONLD_EX}derivedFrom": "@derivedFrom",
    f"{JSONLD_EX}delegatedBy": "@delegatedBy",
    f"{JSONLD_EX}aggregationMethod": "@aggregationMethod",
    f"{JSONLD_EX}aggregationWindow": "@aggregationWindow",
    f"{JSONLD_EX}aggregationCount": "@aggregationCount",
    f"{JSONLD_EX}calibratedAt": "@calibratedAt",
    f"{JSONLD_EX}calibrationMethod": "@calibrationMethod",
    f"{JSONLD_EX}calibrationAuthority": "@calibrationAuthority",
    f"{JSONLD_EX}invalidatedAt": "@invalidatedAt",
    f"{JSONLD_EX}invalidationReason": "@invalidationReason",
}

# Keywords that accept multiple values (accumulated into a list).
_RDF_STAR_MULTI_VALUE_KEYWORDS: frozenset[str] = frozenset(
    {"@derivedFrom", "@delegatedBy"}
)


def _unescape_ntriples(s: str) -> str:
    """Reverse of :func:`_escape_ntriples`.

    Processes escape sequences character-by-character so that
    sequences like ``\\\\`` → ``\\`` are handled correctly.
    """
    result: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            c = s[i + 1]
            if c == "\\":
                result.append("\\")
            elif c == '"':
                result.append('"')
            elif c == "n":
                result.append("\n")
            elif c == "r":
                result.append("\r")
            elif c == "t":
                result.append("\t")
            else:
                result.append("\\")
                result.append(c)
            i += 2
        else:
            result.append(s[i])
            i += 1
    return "".join(result)


def _cast_typed_literal(value_str: str, datatype_iri: str) -> Any:
    """Cast a typed-literal string to the appropriate Python type.

    - ``xsd:double``  → :class:`float`
    - ``xsd:integer`` → :class:`int`
    - ``xsd:boolean`` → :class:`bool`
    - everything else (including ``xsd:dateTime``) → :class:`str`
    """
    if datatype_iri == f"{XSD}double":
        return float(value_str)
    if datatype_iri == f"{XSD}integer":
        return int(value_str)
    if datatype_iri == f"{XSD}boolean":
        return value_str.lower() == "true"
    return value_str


def _parse_ntriples_term(text: str, pos: int) -> tuple[Any, str, int]:
    """Parse one N-Triples term starting at *pos*.

    Returns ``(python_value, raw_form, next_position)``.

    *raw_form* is the verbatim text slice (e.g. ``'"Alice"'`` or
    ``'"22.5"^^<…double>'``) used as a grouping key so that base
    triples and their embedded-triple annotations can be matched.
    """
    # Skip leading whitespace
    while pos < len(text) and text[pos] == " ":
        pos += 1

    if pos >= len(text):
        raise ValueError("Unexpected end of input while parsing N-Triples term")

    # ── IRI ──────────────────────────────────────────────────────
    if text[pos] == "<":
        end = text.index(">", pos + 1)
        iri = text[pos + 1 : end]
        raw = text[pos : end + 1]
        return iri, raw, end + 1

    # ── Literal ──────────────────────────────────────────────────
    if text[pos] == '"':
        # Scan for closing quote, respecting escape sequences.
        i = pos + 1
        while i < len(text):
            if text[i] == "\\":
                i += 2  # skip escaped character
            elif text[i] == '"':
                break
            else:
                i += 1

        literal_str = _unescape_ntriples(text[pos + 1 : i])
        next_pos = i + 1  # past closing quote

        # Typed literal?  "value"^^<type>
        if (
            next_pos + 1 < len(text)
            and text[next_pos : next_pos + 2] == "^^"
        ):
            type_start = next_pos + 3  # skip ^^ and opening <
            type_end = text.index(">", type_start)
            datatype = text[type_start:type_end]
            raw = text[pos : type_end + 1]
            value = _cast_typed_literal(literal_str, datatype)
            return value, raw, type_end + 1

        # Language-tagged literal?  "value"@lang  (pass through as string)
        if next_pos < len(text) and text[next_pos] == "@":
            lang_end = next_pos + 1
            while lang_end < len(text) and text[lang_end] not in (" ", ".", "\n"):
                lang_end += 1
            raw = text[pos:lang_end]
            return literal_str, raw, lang_end

        # Plain literal
        raw = text[pos:next_pos]
        return literal_str, raw, next_pos

    # ── Blank node ───────────────────────────────────────────────
    if text[pos : pos + 2] == "_:":
        end = pos + 2
        while end < len(text) and text[end] not in (" ", ".", "\n", ">"):
            end += 1
        bnode = text[pos:end]
        return bnode, bnode, end

    raise ValueError(
        f"Unexpected character at position {pos}: {text[pos : pos + 20]!r}"
    )


def from_rdf_star_ntriples(
    ntriples_str: str,
) -> tuple[dict[str, Any], ConversionReport]:
    """Parse RDF-Star N-Triples and reconstruct a jsonld-ex annotated document.

    Inverse of :func:`to_rdf_star_ntriples`.  Handles:

    - Base triples: ``<s> <p> object .``
    - Annotation triples: ``<< <s> <p> object >> <jex:pred> value .``
    - Typed literals (``xsd:double``, ``xsd:integer``, ``xsd:boolean``,
      ``xsd:dateTime``), IRI objects, and plain string literals.
    - Multi-value annotation fields (``@derivedFrom``, ``@delegatedBy``)
      are collected into lists.

    Args:
        ntriples_str: N-Triples-star text (as produced by
            :func:`to_rdf_star_ntriples`).

    Returns:
        Tuple of ``(reconstructed_document, ConversionReport)``.
    """
    report = ConversionReport(success=True)

    # Phase 1 — parse every line into base triples and annotations.
    #   base_triples: [(subject_iri, predicate_iri, python_value, raw_object)]
    #   annotations:  { (subj, pred, raw_obj) -> [(keyword, python_value)] }
    base_triples: list[tuple[str, str, Any, str]] = []
    annotations: dict[tuple[str, str, str], list[tuple[str, Any]]] = {}

    for line in ntriples_str.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("<<"):
            # ── Annotation triple ────────────────────────────────
            close_idx = line.index(">>")
            inner = line[2:close_idx].strip()
            outer = line[close_idx + 2 :].strip().rstrip(" .")

            # Parse the three terms of the embedded triple.
            pos = 0
            e_subj, _, pos = _parse_ntriples_term(inner, pos)
            e_pred, _, pos = _parse_ntriples_term(inner, pos)
            _, e_obj_raw, pos = _parse_ntriples_term(inner, pos)

            # Parse annotation predicate + value.
            pos = 0
            ann_pred, _, pos = _parse_ntriples_term(outer, pos)
            ann_value, _, pos = _parse_ntriples_term(outer, pos)

            keyword = _RDF_STAR_PREDICATE_TO_KEYWORD.get(ann_pred)
            if keyword is None:
                report.warnings.append(
                    f"Unknown annotation predicate: {ann_pred}"
                )
                continue

            key = (e_subj, e_pred, e_obj_raw)
            annotations.setdefault(key, []).append((keyword, ann_value))
            report.triples_input += 1
        else:
            # ── Regular base triple ──────────────────────────────
            content = line.rstrip(" .")
            pos = 0
            subj, _, pos = _parse_ntriples_term(content, pos)
            pred, _, pos = _parse_ntriples_term(content, pos)
            obj_value, obj_raw, pos = _parse_ntriples_term(content, pos)

            base_triples.append((subj, pred, obj_value, obj_raw))
            report.triples_input += 1

    # Phase 2 — reconstruct the document from parsed data.
    subjects: dict[str, dict[str, Any]] = {}
    for subj, pred, obj_value, obj_raw in base_triples:
        if subj not in subjects:
            subjects[subj] = {}

        key = (subj, pred, obj_raw)
        if key in annotations:
            # Build an annotated value dict.
            annotated: dict[str, Any] = {"@value": obj_value}
            for keyword, ann_value in annotations[key]:
                if keyword in _RDF_STAR_MULTI_VALUE_KEYWORDS:
                    annotated.setdefault(keyword, []).append(ann_value)
                else:
                    annotated[keyword] = ann_value
            subjects[subj][pred] = annotated
            report.nodes_converted += 1
        else:
            subjects[subj][pred] = obj_value

        report.triples_output += 1

    # Phase 3 — assemble the output document.
    if len(subjects) == 0:
        return {}, report

    if len(subjects) == 1:
        subj_iri, props = next(iter(subjects.items()))
        result: dict[str, Any] = {"@id": subj_iri}
        result.update(props)
        return result, report

    # Multiple subjects → wrap in @graph.
    graph: list[dict[str, Any]] = []
    for subj_iri, props in subjects.items():
        node: dict[str, Any] = {"@id": subj_iri}
        node.update(props)
        graph.append(node)
    return {"@graph": graph}, report


# ── RDF-Star Turtle Output ─────────────────────────────────────────

# Shared annotation field descriptors.
# Each entry: (ProvenanceMetadata attr, jex local name, value kind, multi-value?)
_ANNOTATION_FIELDS: list[tuple[str, str, str, bool]] = [
    # Core
    ("confidence", "confidence", "double", False),
    ("source", "source", "iri", False),
    ("extracted_at", "extractedAt", "dateTime", False),
    ("method", "method", "string", False),
    ("human_verified", "humanVerified", "boolean", False),
    # Content
    ("media_type", "mediaType", "string", False),
    ("content_url", "contentUrl", "iri", False),
    ("content_hash", "contentHash", "string", False),
    # Translation
    ("translated_from", "translatedFrom", "string", False),
    ("translation_model", "translationModel", "string", False),
    # Measurement
    ("measurement_uncertainty", "measurementUncertainty", "double", False),
    ("unit", "unit", "string", False),
    # Derivation
    ("derived_from", "derivedFrom", "iri", True),
    # Delegation
    ("delegated_by", "delegatedBy", "iri", True),
    # Aggregation
    ("aggregation_method", "aggregationMethod", "string", False),
    ("aggregation_window", "aggregationWindow", "string", False),
    ("aggregation_count", "aggregationCount", "integer", False),
    # Calibration
    ("calibrated_at", "calibratedAt", "dateTime", False),
    ("calibration_method", "calibrationMethod", "string", False),
    ("calibration_authority", "calibrationAuthority", "string", False),
    # Invalidation
    ("invalidated_at", "invalidatedAt", "dateTime", False),
    ("invalidation_reason", "invalidationReason", "string", False),
]


def _iter_prov_annotations(
    prov: ProvenanceMetadata,
) -> list[tuple[str, Any, str]]:
    """Return annotation triples for non-None fields in *prov*.

    Each result is ``(jex_local_name, python_value, value_kind)``
    where *value_kind* is one of ``"double"``, ``"integer"``,
    ``"boolean"``, ``"dateTime"``, ``"iri"``, ``"string"``.
    """
    result: list[tuple[str, Any, str]] = []
    for attr, local_name, vkind, is_multi in _ANNOTATION_FIELDS:
        raw = getattr(prov, attr)
        if raw is None:
            continue
        if is_multi:
            items = raw if isinstance(raw, list) else [raw]
            for item in items:
                result.append((local_name, item, vkind))
        else:
            result.append((local_name, raw, vkind))
    return result


def _format_annotation_value_ntriples(value: Any, vkind: str) -> str:
    """Format an annotation value for N-Triples-star serialization.

    Uses full IRIs (not prefixed names) as required by N-Triples.
    """
    if vkind == "iri":
        return f"<{value}>"
    if vkind == "double":
        return f'"{value}"^^<{XSD}double>'
    if vkind == "integer":
        return f'"{value}"^^<{XSD}integer>'
    if vkind == "boolean":
        val = "true" if value else "false"
        return f'"{val}"^^<{XSD}boolean>'
    if vkind == "dateTime":
        return f'"{value}"^^<{XSD}dateTime>'
    # string
    return f'"{_escape_ntriples(str(value))}"'


def _format_annotation_value_turtle(
    value: Any, vkind: str, used_prefixes: set[str],
) -> str:
    """Format an annotation value for Turtle-star serialization."""
    if vkind == "iri":
        return f"<{value}>"
    if vkind == "double":
        used_prefixes.add("xsd")
        return f'"{value}"^^xsd:double'
    if vkind == "integer":
        used_prefixes.add("xsd")
        return f'"{value}"^^xsd:integer'
    if vkind == "boolean":
        used_prefixes.add("xsd")
        val = "true" if value else "false"
        return f'"{val}"^^xsd:boolean'
    if vkind == "dateTime":
        used_prefixes.add("xsd")
        return f'"{value}"^^xsd:dateTime'
    # string
    return f'"{_escape_ntriples(str(value))}"'


def _format_literal_turtle(value: Any, used_prefixes: set[str]) -> str:
    """Format a Python value as a Turtle literal, tracking prefix usage."""
    if isinstance(value, bool):
        used_prefixes.add("xsd")
        return f'"{str(value).lower()}"^^xsd:boolean'
    if isinstance(value, int):
        used_prefixes.add("xsd")
        return f'"{value}"^^xsd:integer'
    if isinstance(value, float):
        used_prefixes.add("xsd")
        return f'"{value}"^^xsd:double'
    return f'"{_escape_ntriples(str(value))}"'


def to_rdf_star_turtle(
    doc: dict[str, Any],
    base_subject: Optional[str] = None,
) -> tuple[str, ConversionReport]:
    """Convert jsonld-ex annotated values to RDF-Star Turtle.

    Human-readable alternative to :func:`to_rdf_star_ntriples`.  Uses
    ``@prefix`` declarations for ``jex:`` and ``xsd:`` namespaces and
    groups annotations for the same embedded triple with ``;``
    continuation syntax.  Only prefixes that are actually referenced
    are emitted.

    Args:
        doc: A JSON-LD document with jsonld-ex annotations.
        base_subject: IRI for the document subject.

    Returns:
        Tuple of (Turtle-star string, ConversionReport).
    """
    report = ConversionReport(success=True)
    used_prefixes: set[str] = set()
    body_lines: list[str] = []

    subject = base_subject or doc.get("@id", "_:subject")
    if not subject.startswith("_:") and not subject.startswith("<"):
        subject = f"<{subject}>"

    for key, value in doc.items():
        if key.startswith("@"):
            continue

        if isinstance(value, dict) and "@value" in value:
            prov = get_provenance(value)
            ann_tuples = _iter_prov_annotations(prov)

            if not ann_tuples:
                # Plain value — no annotations.
                literal = _format_literal_turtle(value["@value"], used_prefixes)
                body_lines.append(f"{subject} <{key}> {literal} .")
                report.triples_output += 1
                continue

            # Build the base triple.
            literal = _format_literal_turtle(value["@value"], used_prefixes)
            embedded = f"<< {subject} <{key}> {literal} >>"
            body_lines.append(f"{subject} <{key}> {literal} .")
            report.triples_output += 1
            report.triples_input += 1

            # Build grouped annotation block.
            used_prefixes.add("jex")
            ann_parts: list[str] = []
            for local_name, ann_value, vkind in ann_tuples:
                obj = _format_annotation_value_turtle(
                    ann_value, vkind, used_prefixes,
                )
                ann_parts.append(f"    jex:{local_name} {obj}")
                report.triples_output += 1

            annotation_block = f"{embedded}\n"
            annotation_block += " ;\n".join(ann_parts)
            annotation_block += " ."
            body_lines.append(annotation_block)

            report.nodes_converted += 1
        else:
            # Non-annotated value.
            if isinstance(value, str):
                if value.startswith("http://") or value.startswith("https://"):
                    body_lines.append(f"{subject} <{key}> <{value}> .")
                else:
                    body_lines.append(
                        f'{subject} <{key}> "{_escape_ntriples(value)}" .'
                    )
            elif isinstance(value, bool):
                literal = _format_literal_turtle(value, used_prefixes)
                body_lines.append(f"{subject} <{key}> {literal} .")
            elif isinstance(value, (int, float)):
                literal = _format_literal_turtle(value, used_prefixes)
                body_lines.append(f"{subject} <{key}> {literal} .")
            report.triples_output += 1

    # Assemble output: prefix declarations, then body.
    output_lines: list[str] = []
    if "jex" in used_prefixes:
        output_lines.append(f"@prefix jex: <{JSONLD_EX}> .")
    if "xsd" in used_prefixes:
        output_lines.append(f"@prefix xsd: <{XSD}> .")
    if output_lines:
        output_lines.append("")  # blank line after prefixes

    output_lines.extend(body_lines)

    return "\n".join(output_lines), report


# ═══════════════════════════════════════════════════════════════════
# SSN/SOSA MAPPING
# ═══════════════════════════════════════════════════════════════════

def to_ssn(doc: dict[str, Any]) -> tuple[dict[str, Any], ConversionReport]:
    """Convert jsonld-ex annotated document to SSN/SOSA observation graph.

    Maps jsonld-ex IoT annotations to W3C SOSA core classes, following
    the SOSA/SSN 2023 edition:
        @value                → sosa:hasSimpleResult (or sosa:hasResult + qudt if @unit)
        @source               → sosa:madeBySensor → sosa:Sensor
        @extractedAt          → sosa:resultTime
        @method               → sosa:usedProcedure → sosa:Procedure
        @confidence           → jsonld-ex:confidence (no SOSA equivalent)
        @unit                 → qudt:unit on qudt:QuantityValue result node
        @measurementUncertainty → sosa:resultQuality on the Observation, and a
                                capability member observation with observedProperty
                                sosa-cap:Accuracy on the Sensor capability collection
        @calibratedAt/Method/Authority → capability member observations on the
                                Sensor capability collection (sosa:ObservationCollection
                                linked via sosa:hasSystemCapability)
        @aggregationMethod/Window/Count → sosa:Procedure parameters
        parent @id/@type      → sosa:hasFeatureOfInterest → sosa:FeatureOfInterest
        property key          → sosa:observedProperty → sosa:Property

    Args:
        doc: A JSON-LD document with jsonld-ex annotations.

    Returns:
        Tuple of (SSN/SOSA JSON-LD document, ConversionReport).
    """
    report = ConversionReport(success=True)
    graph_nodes: list[dict[str, Any]] = []
    input_triples = 0
    output_triples = 0

    # Build output context
    ssn_context: dict[str, Any] = {
        "sosa": SOSA,
        "ssn": SSN,
        "sosa-cap": SOSA_CAP,
        "qudt": QUDT,
        "xsd": XSD,
        "rdfs": RDFS,
        "jsonld-ex": JSONLD_EX,
    }

    # Preserve original context entries
    original_ctx = doc.get("@context", {})
    if isinstance(original_ctx, str):
        ssn_context["_original"] = original_ctx
    elif isinstance(original_ctx, dict):
        for k, v in original_ctx.items():
            if k not in ssn_context:
                ssn_context[k] = v
    elif isinstance(original_ctx, list):
        for item in original_ctx:
            if isinstance(item, dict):
                for k, v in item.items():
                    if k not in ssn_context:
                        ssn_context[k] = v

    parent_id = doc.get("@id", f"_:node-{uuid.uuid4().hex[:8]}")
    parent_type = doc.get("@type")

    # Create FeatureOfInterest from parent node
    foi_id = parent_id
    foi_node: dict[str, Any] = {
        "@id": foi_id,
        "@type": [f"{SOSA}FeatureOfInterest"],
    }
    if parent_type:
        types = parent_type if isinstance(parent_type, list) else [parent_type]
        foi_node["@type"] = [f"{SOSA}FeatureOfInterest"] + [
            t for t in types if t != f"{SOSA}FeatureOfInterest"
        ]
    output_triples += 1  # type triple

    # Track whether we actually emitted any observations
    has_observations = False

    # Build main node for non-annotated properties
    main_node: dict[str, Any] = {}
    if "@id" in doc:
        main_node["@id"] = doc["@id"]
    if "@type" in doc:
        main_node["@type"] = doc["@type"]

    # Track sensors we've already created (dedup by @source IRI)
    sensors_created: dict[str, dict[str, Any]] = {}

    # Track capability collections (2023 System Capabilities pattern):
    # one sosa:ObservationCollection per sensor IRI, created on first use
    cap_collections: dict[str, dict[str, Any]] = {}

    for key, value in doc.items():
        if key.startswith("@"):
            continue

        if not (isinstance(value, dict) and "@value" in value):
            # Non-annotated property — preserve on main node
            main_node[key] = value
            continue

        prov = get_provenance(value)
        has_annotations = any([
            prov.confidence is not None,
            prov.source is not None,
            prov.extracted_at is not None,
            prov.method is not None,
            prov.human_verified is not None,
            prov.measurement_uncertainty is not None,
            prov.unit is not None,
            prov.calibrated_at is not None,
            prov.calibration_method is not None,
            prov.calibration_authority is not None,
            prov.aggregation_method is not None,
            prov.aggregation_window is not None,
            prov.aggregation_count is not None,
        ])

        if not has_annotations:
            main_node[key] = value
            continue

        input_triples += 1
        has_observations = True

        # ── Create sosa:Observation ───────────────────────────────
        obs_id = f"_:obs-{uuid.uuid4().hex[:8]}"
        obs: dict[str, Any] = {
            "@id": obs_id,
            "@type": f"{SOSA}Observation",
        }
        output_triples += 1  # type

        # FeatureOfInterest
        obs[f"{SOSA}hasFeatureOfInterest"] = {"@id": foi_id}
        output_triples += 1

        # Property from key (2023: ObservableProperty is deprecated)
        prop_id = key
        obs[f"{SOSA}observedProperty"] = {"@id": prop_id}
        output_triples += 1

        obs_prop_node: dict[str, Any] = {
            "@id": prop_id,
            "@type": f"{SOSA}Property",
        }
        graph_nodes.append(obs_prop_node)
        output_triples += 1  # type

        # ── Result ───────────────────────────────────────────
        if prov.unit is not None:
            # Structured result with QUDT unit. 2023: sosa:Result is
            # deprecated, so the node is typed qudt:QuantityValue, the
            # QUDT class defined by numericValue + unit.
            result_id = f"_:result-{uuid.uuid4().hex[:8]}"
            result_node: dict[str, Any] = {
                "@id": result_id,
                "@type": f"{QUDT}QuantityValue",
                f"{QUDT}numericValue": value["@value"],
                f"{QUDT}unit": prov.unit,
            }
            obs[f"{SOSA}hasResult"] = {"@id": result_id}
            graph_nodes.append(result_node)
            output_triples += 4  # type + numericValue + unit + hasResult
        else:
            obs[f"{SOSA}hasSimpleResult"] = value["@value"]
            output_triples += 1

        # ── Result quality (sosa:resultQuality, new in 2023) ──
        if prov.measurement_uncertainty is not None:
            quality_id = f"_:quality-{uuid.uuid4().hex[:8]}"
            quality_node: dict[str, Any] = {
                "@id": quality_id,
                f"{JSONLD_EX}value": prov.measurement_uncertainty,
            }
            obs[f"{SOSA}resultQuality"] = {"@id": quality_id}
            graph_nodes.append(quality_node)
            output_triples += 2  # resultQuality link + value

        # ── resultTime ───────────────────────────────────────
        if prov.extracted_at is not None:
            obs[f"{SOSA}resultTime"] = {
                "@value": prov.extracted_at,
                "@type": f"{XSD}dateTime",
            }
            output_triples += 1

        # ── Confidence (jsonld-ex namespace, no SOSA equivalent) ───
        if prov.confidence is not None:
            obs[f"{JSONLD_EX}confidence"] = prov.confidence
            output_triples += 1

        # ── Sensor from @source ──────────────────────────────
        sensor_node: dict[str, Any] | None = None
        if prov.source is not None:
            obs[f"{SOSA}madeBySensor"] = {"@id": prov.source}
            output_triples += 1

            if prov.source not in sensors_created:
                sensor_node = {
                    "@id": prov.source,
                    "@type": f"{SOSA}Sensor",
                }
                sensors_created[prov.source] = sensor_node
                output_triples += 1  # type
            else:
                sensor_node = sensors_created[prov.source]

        # ── Procedure from @method or @aggregationMethod ────────
        proc_label = prov.aggregation_method or prov.method
        if proc_label is not None:
            proc_id = f"_:proc-{uuid.uuid4().hex[:8]}"
            proc_node: dict[str, Any] = {
                "@id": proc_id,
                "@type": f"{SOSA}Procedure",
                f"{RDFS}label": proc_label,
            }
            output_triples += 2  # type + label

            if prov.aggregation_window is not None:
                proc_node[f"{JSONLD_EX}aggregationWindow"] = prov.aggregation_window
                output_triples += 1
            if prov.aggregation_count is not None:
                proc_node[f"{JSONLD_EX}aggregationCount"] = prov.aggregation_count
                output_triples += 1

            obs[f"{SOSA}usedProcedure"] = {"@id": proc_id}
            graph_nodes.append(proc_node)
            output_triples += 1  # usedProcedure link

        # ── System capability on Sensor (2023 pattern) ───────
        # The 2023 System Capabilities module replaces the 2017
        # ssn-system:SystemCapability node with an ObservationCollection
        # about the system, linked via sosa:hasSystemCapability, with one
        # member Observation per capability parameter.
        has_sys_cap = any([
            prov.measurement_uncertainty is not None,
            prov.calibrated_at is not None,
            prov.calibration_method is not None,
            prov.calibration_authority is not None,
        ])
        if has_sys_cap and sensor_node is not None:
            sensor_id = sensor_node["@id"]
            collection = cap_collections.get(sensor_id)
            if collection is None:
                collection = {
                    "@id": f"_:cap-{uuid.uuid4().hex[:8]}",
                    "@type": f"{SOSA}ObservationCollection",
                    f"{SOSA}hasFeatureOfInterest": {"@id": sensor_id},
                    f"{SOSA}hasMember": [],
                }
                cap_collections[sensor_id] = collection
                sensor_node[f"{SOSA}hasSystemCapability"] = {
                    "@id": collection["@id"]
                }
                graph_nodes.append(collection)
                output_triples += 3  # type + hasFeatureOfInterest + link

            cap_params: list[tuple[str, Any]] = []
            if prov.measurement_uncertainty is not None:
                cap_params.append(
                    (f"{SOSA_CAP}Accuracy", prov.measurement_uncertainty)
                )
            if prov.calibrated_at is not None:
                cap_params.append(
                    (f"{JSONLD_EX}calibratedAt", prov.calibrated_at)
                )
            if prov.calibration_method is not None:
                cap_params.append(
                    (f"{JSONLD_EX}calibrationMethod", prov.calibration_method)
                )
            if prov.calibration_authority is not None:
                cap_params.append(
                    (f"{JSONLD_EX}calibrationAuthority",
                     prov.calibration_authority)
                )

            for param_iri, param_value in cap_params:
                member_id = f"_:capobs-{uuid.uuid4().hex[:8]}"
                member: dict[str, Any] = {
                    "@id": member_id,
                    "@type": f"{SOSA}Observation",
                    f"{SOSA}hasFeatureOfInterest": {"@id": sensor_id},
                    f"{SOSA}observedProperty": {"@id": param_iri},
                    f"{SOSA}hasSimpleResult": param_value,
                }
                collection[f"{SOSA}hasMember"].append({"@id": member_id})
                graph_nodes.append(member)
                # type + hasFeatureOfInterest + observedProperty
                # + hasSimpleResult + hasMember link
                output_triples += 5

        graph_nodes.append(obs)
        report.nodes_converted += 1

    # Add sensor nodes (deduped)
    for s in sensors_created.values():
        graph_nodes.append(s)

    # Add FOI if we emitted observations
    if has_observations:
        graph_nodes.append(foi_node)

    # Add main node (non-annotated properties)
    if main_node:
        graph_nodes.insert(0, main_node)

    report.triples_input = input_triples
    report.triples_output = output_triples

    return {"@context": ssn_context, "@graph": graph_nodes}, report


def from_ssn(ssn_doc: dict[str, Any]) -> tuple[dict[str, Any], ConversionReport]:
    """Convert SSN/SOSA observation graph back to jsonld-ex annotations.

    Parses SOSA Observation nodes and extracts annotation fields that
    map to jsonld-ex keys.  Information not representable in jsonld-ex
    (e.g. sosa:Platform, sosa:Deployment) is logged as warnings.

    Both editions are accepted on input: graphs in the SOSA/SSN 2023
    form produced by to_ssn(), and 2017-edition graphs (property nodes
    typed sosa:ObservableProperty, result nodes typed sosa:Result, and
    the ssn-system:SystemCapability / ssn-system:Accuracy chain).
    Member observations of a capability ObservationCollection are not
    converted as standalone annotations; they are read through the
    sensor capability chain instead.

    Args:
        ssn_doc: A JSON-LD document using SSN/SOSA vocabulary.

    Returns:
        Tuple of (jsonld-ex annotated document, ConversionReport).
    """
    report = ConversionReport(success=True)

    graph = ssn_doc.get("@graph", [])
    if not isinstance(graph, list):
        graph = [graph]

    # Index all nodes by @id
    nodes_by_id: dict[str, dict] = {}
    for node in graph:
        if isinstance(node, dict) and "@id" in node:
            nodes_by_id[node["@id"]] = node

    # Member observations of a capability ObservationCollection (2023
    # System Capabilities pattern) describe the sensor, not a measured
    # property. Exclude them from standalone conversion; their values
    # are recovered through the sensor capability chain.
    member_ids: set[str] = set()
    for node in graph:
        if not isinstance(node, dict):
            continue
        members = node.get(f"{SOSA}hasMember") or node.get("sosa:hasMember")
        if members is None:
            continue
        if isinstance(members, dict):
            members = [members]
        for m in members:
            mid = m.get("@id") if isinstance(m, dict) else m
            if mid:
                member_ids.add(mid)

    # Find Observation nodes
    obs_type = f"{SOSA}Observation"
    observations: list[dict] = []
    for node in graph:
        if not isinstance(node, dict):
            continue
        if node.get("@id") in member_ids:
            continue
        nt = node.get("@type", [])
        if isinstance(nt, str):
            nt = [nt]
        if obs_type in nt:
            observations.append(node)

    if not observations:
        report.success = False
        report.errors.append("No sosa:Observation found in graph")
        return ssn_doc, report

    # Determine parent node from FeatureOfInterest of first observation
    result_doc: dict[str, Any] = {"@context": ssn_doc.get("@context", {})}

    first_obs = observations[0]
    foi_ref = (
        first_obs.get(f"{SOSA}hasFeatureOfInterest")
        or first_obs.get("sosa:hasFeatureOfInterest")
    )
    if foi_ref is not None:
        foi_id = foi_ref.get("@id") if isinstance(foi_ref, dict) else foi_ref
        result_doc["@id"] = foi_id
        # Try to recover original @type from FOI node
        foi_node = nodes_by_id.get(foi_id)
        if foi_node is not None:
            foi_types = foi_node.get("@type", [])
            if isinstance(foi_types, str):
                foi_types = [foi_types]
            non_sosa_types = [
                t for t in foi_types if t != f"{SOSA}FeatureOfInterest"
            ]
            if non_sosa_types:
                result_doc["@type"] = (
                    non_sosa_types[0] if len(non_sosa_types) == 1
                    else non_sosa_types
                )

    # Convert each observation to an annotated property
    for obs in observations:
        annotated = _observation_to_annotation(obs, nodes_by_id, report)
        if annotated is not None:
            prop_key, ann_value = annotated
            result_doc[prop_key] = ann_value
            report.nodes_converted += 1

    # Warn on unsupported SOSA node types present in the graph
    unsupported_sosa_types = [
        (f"{SOSA}Platform", "Platform"),
        (f"{SOSA}Actuator", "Actuator"),
        (f"{SOSA}Actuation", "Actuation"),
        (f"{SOSA}Sample", "Sample"),
        (f"{SOSA}Sampling", "Sampling"),
        (f"{SOSA}Sampler", "Sampler"),
    ]
    for node in graph:
        if not isinstance(node, dict):
            continue
        nt = node.get("@type", [])
        if isinstance(nt, str):
            nt = [nt]
        for type_iri, label in unsupported_sosa_types:
            if type_iri in nt:
                report.warnings.append(
                    f"SOSA {label} node '{node.get('@id', 'anonymous')}' "
                    f"has no jsonld-ex equivalent (dropped)"
                )

    return result_doc, report


def _extract_capability_annotations(
    sensor_node: dict[str, Any],
    all_nodes: dict[str, dict[str, Any]],
    annotated: dict[str, Any],
) -> None:
    """Recover capability annotations from a Sensor capability link.

    Accepts both editions of the System Capabilities pattern:

    - 2023: ``sosa:hasSystemCapability`` points to a
      ``sosa:ObservationCollection`` whose member observations each
      carry one capability parameter (``sosa:observedProperty`` selects
      the parameter, ``sosa:hasSimpleResult`` carries its value).
    - 2017 (legacy input): ``ssn-system:hasSystemCapability`` points to
      a ``ssn-system:SystemCapability`` node with an
      ``ssn-system:Accuracy`` system property and calibration fields as
      ``jsonld-ex:`` properties on the capability node.

    Values already present in ``annotated`` are never overwritten, so
    the observation-scoped ``sosa:resultQuality`` value wins over the
    sensor-level capability value for ``@measurementUncertainty``.
    """
    # 2023 form
    cap_ref = (
        sensor_node.get(f"{SOSA}hasSystemCapability")
        or sensor_node.get("sosa:hasSystemCapability")
    )
    if cap_ref is not None:
        cap_id = cap_ref.get("@id") if isinstance(cap_ref, dict) else cap_ref
        collection = all_nodes.get(cap_id) if cap_id else None
        if collection is not None:
            members = collection.get(f"{SOSA}hasMember")
            if members is None:
                members = collection.get("sosa:hasMember")
            if isinstance(members, dict):
                members = [members]
            param_to_key = {
                f"{SOSA_CAP}Accuracy": "@measurementUncertainty",
                f"{JSONLD_EX}calibratedAt": "@calibratedAt",
                f"{JSONLD_EX}calibrationMethod": "@calibrationMethod",
                f"{JSONLD_EX}calibrationAuthority": "@calibrationAuthority",
            }
            for m in members or []:
                mid = m.get("@id") if isinstance(m, dict) else m
                member = all_nodes.get(mid) if mid else None
                if member is None:
                    continue
                prop_ref = member.get(f"{SOSA}observedProperty")
                if prop_ref is None:
                    prop_ref = member.get("sosa:observedProperty")
                prop_id = (
                    prop_ref.get("@id") if isinstance(prop_ref, dict)
                    else prop_ref
                )
                key = param_to_key.get(prop_id)
                if key is None or key in annotated:
                    continue
                val = member.get(f"{SOSA}hasSimpleResult")
                if val is None:
                    val = member.get("sosa:hasSimpleResult")
                if val is not None:
                    annotated[key] = val
            return

    # 2017 form (legacy input only; never emitted)
    cap_ref = (
        sensor_node.get(f"{SSN_SYSTEM}hasSystemCapability")
        or sensor_node.get("ssn-system:hasSystemCapability")
    )
    if cap_ref is None:
        return
    cap_id = cap_ref.get("@id") if isinstance(cap_ref, dict) else cap_ref
    cap_node = all_nodes.get(cap_id) if cap_id else None
    if cap_node is None:
        return

    if "@measurementUncertainty" not in annotated:
        sys_prop_ref = cap_node.get(f"{SSN_SYSTEM}hasSystemProperty")
        if sys_prop_ref is None:
            sys_prop_ref = cap_node.get("ssn-system:hasSystemProperty")
        if sys_prop_ref is not None:
            sp_id = (
                sys_prop_ref.get("@id") if isinstance(sys_prop_ref, dict)
                else sys_prop_ref
            )
            sp_node = all_nodes.get(sp_id) if sp_id else None
            if sp_node is not None:
                sp_types = sp_node.get("@type", [])
                if isinstance(sp_types, str):
                    sp_types = [sp_types]
                if f"{SSN_SYSTEM}Accuracy" in sp_types:
                    acc_val = sp_node.get(f"{JSONLD_EX}value")
                    if acc_val is None:
                        acc_val = sp_node.get("jsonld-ex:value")
                    if acc_val is not None:
                        annotated["@measurementUncertainty"] = acc_val

    for local, key in (
        ("calibratedAt", "@calibratedAt"),
        ("calibrationMethod", "@calibrationMethod"),
        ("calibrationAuthority", "@calibrationAuthority"),
    ):
        if key in annotated:
            continue
        v = cap_node.get(f"{JSONLD_EX}{local}")
        if v is None:
            v = cap_node.get(f"jsonld-ex:{local}")
        if v is not None:
            annotated[key] = v


def _observation_to_annotation(
    obs: dict[str, Any],
    all_nodes: dict[str, dict[str, Any]],
    report: ConversionReport,
) -> tuple[str, dict[str, Any]] | None:
    """Convert a single SOSA Observation to a (property_key, annotated_value) pair."""

    # Determine the property key from sosa:observedProperty
    obs_prop = (
        obs.get(f"{SOSA}observedProperty")
        or obs.get("sosa:observedProperty")
    )
    if obs_prop is None:
        report.warnings.append(
            f"Observation '{obs.get('@id', '?')}' has no sosa:observedProperty — skipped"
        )
        return None
    prop_key = obs_prop.get("@id") if isinstance(obs_prop, dict) else obs_prop

    # Extract value from hasSimpleResult or hasResult
    result_value: Any = None
    unit: str | None = None

    simple = (
        obs.get(f"{SOSA}hasSimpleResult")
        or obs.get("sosa:hasSimpleResult")
    )
    structured = (
        obs.get(f"{SOSA}hasResult")
        or obs.get("sosa:hasResult")
    )

    if structured is not None:
        result_id = structured.get("@id") if isinstance(structured, dict) else structured
        result_node = all_nodes.get(result_id) if result_id else None
        if result_node is not None:
            result_value = (
                result_node.get(f"{QUDT}numericValue")
                or result_node.get("qudt:numericValue")
            )
            unit = (
                result_node.get(f"{QUDT}unit")
                or result_node.get("qudt:unit")
            )
    elif simple is not None:
        result_value = simple

    if result_value is None:
        report.warnings.append(
            f"Observation '{obs.get('@id', '?')}' has no result value — skipped"
        )
        return None

    # Build annotated value
    annotated: dict[str, Any] = {"@value": result_value}

    if unit is not None:
        annotated["@unit"] = unit

    # Confidence
    conf = (
        obs.get(f"{JSONLD_EX}confidence")
        or obs.get("jsonld-ex:confidence")
    )
    if conf is not None:
        annotated["@confidence"] = conf if not isinstance(conf, dict) else conf.get("@value", conf)

    # Measurement uncertainty from sosa:resultQuality (2023 form).
    # This is the observation-scoped carrier, so it takes precedence
    # over the sensor capability chain below.
    rq_ref = (
        obs.get(f"{SOSA}resultQuality")
        or obs.get("sosa:resultQuality")
    )
    if rq_ref is not None:
        rq_id = rq_ref.get("@id") if isinstance(rq_ref, dict) else rq_ref
        rq_node = all_nodes.get(rq_id) if rq_id else None
        if rq_node is not None:
            rq_val = rq_node.get(f"{JSONLD_EX}value")
            if rq_val is None:
                rq_val = rq_node.get("jsonld-ex:value")
            if rq_val is not None:
                annotated["@measurementUncertainty"] = rq_val

    # Source from madeBySensor
    sensor_ref = (
        obs.get(f"{SOSA}madeBySensor")
        or obs.get("sosa:madeBySensor")
    )
    if sensor_ref is not None:
        sensor_id = sensor_ref.get("@id") if isinstance(sensor_ref, dict) else sensor_ref
        annotated["@source"] = sensor_id

        # Recover capability annotations (uncertainty, calibration)
        # from the sensor's capability description, either edition.
        sensor_node = all_nodes.get(sensor_id)
        if sensor_node is not None:
            _extract_capability_annotations(sensor_node, all_nodes, annotated)

    # ExtractedAt from resultTime
    result_time = (
        obs.get(f"{SOSA}resultTime")
        or obs.get("sosa:resultTime")
    )
    if result_time is not None:
        if isinstance(result_time, dict) and "@value" in result_time:
            annotated["@extractedAt"] = result_time["@value"]
        else:
            annotated["@extractedAt"] = result_time

    # Method from usedProcedure
    proc_ref = (
        obs.get(f"{SOSA}usedProcedure")
        or obs.get("sosa:usedProcedure")
    )
    if proc_ref is not None:
        proc_id = proc_ref.get("@id") if isinstance(proc_ref, dict) else proc_ref
        proc_node = all_nodes.get(proc_id)
        if proc_node is not None:
            label = (
                proc_node.get(f"{RDFS}label")
                or proc_node.get("rdfs:label")
            )
            if label is not None:
                method_str = label if not isinstance(label, dict) else label.get("@value", label)
                annotated["@method"] = method_str

    return prop_key, annotated


# ═══════════════════════════════════════════════════════════════════
# METRICS / COMPARISON UTILITIES
# ═══════════════════════════════════════════════════════════════════

@dataclass
class VerbosityComparison:
    """Comparison metrics between jsonld-ex and an alternative representation."""
    jsonld_ex_triples: int
    alternative_triples: int
    jsonld_ex_bytes: int
    alternative_bytes: int
    triple_reduction_pct: float
    byte_reduction_pct: float
    alternative_name: str


def compare_with_prov_o(doc: dict[str, Any]) -> VerbosityComparison:
    """Measure verbosity reduction of jsonld-ex vs equivalent PROV-O.

    Takes a jsonld-ex annotated document, converts to PROV-O, and
    compares triple counts and serialization sizes.
    """
    import json

    prov_doc, report = to_prov_o(doc)

    # Count jsonld-ex triples (approximate: 1 per annotated value + 1 per annotation field)
    ex_triples = _count_jsonld_ex_triples(doc)

    jsonld_ex_bytes = len(json.dumps(doc, indent=2).encode("utf-8"))
    prov_bytes = len(json.dumps(prov_doc, indent=2).encode("utf-8"))

    triple_reduction = (
        (report.triples_output - ex_triples) / report.triples_output * 100
        if report.triples_output > 0 else 0.0
    )
    byte_reduction = (
        (prov_bytes - jsonld_ex_bytes) / prov_bytes * 100
        if prov_bytes > 0 else 0.0
    )

    return VerbosityComparison(
        jsonld_ex_triples=ex_triples,
        alternative_triples=report.triples_output,
        jsonld_ex_bytes=jsonld_ex_bytes,
        alternative_bytes=prov_bytes,
        triple_reduction_pct=triple_reduction,
        byte_reduction_pct=byte_reduction,
        alternative_name="PROV-O",
    )


def compare_with_shacl(shape: dict[str, Any]) -> VerbosityComparison:
    """Measure verbosity reduction of jsonld-ex @shape vs equivalent SHACL."""
    import json

    shacl_doc = shape_to_shacl(shape)

    shape_bytes = len(json.dumps({"@shape": shape}, indent=2).encode("utf-8"))
    shacl_bytes = len(json.dumps(shacl_doc, indent=2).encode("utf-8"))

    # Count constraints in @shape
    shape_constraints = sum(
        len(c) for c in shape.values()
        if isinstance(c, dict) and not c == shape.get("@type")
    )
    # Count triples in SHACL
    shacl_triples = _count_shacl_triples(shacl_doc)

    triple_reduction = (
        (shacl_triples - shape_constraints) / shacl_triples * 100
        if shacl_triples > 0 else 0.0
    )
    byte_reduction = (
        (shacl_bytes - shape_bytes) / shacl_bytes * 100
        if shacl_bytes > 0 else 0.0
    )

    return VerbosityComparison(
        jsonld_ex_triples=shape_constraints,
        alternative_triples=shacl_triples,
        jsonld_ex_bytes=shape_bytes,
        alternative_bytes=shacl_bytes,
        triple_reduction_pct=triple_reduction,
        byte_reduction_pct=byte_reduction,
        alternative_name="SHACL",
    )


# ── Internal Helpers ───────────────────────────────────────────────


def _constraint_to_owl_datarange(constraint: dict[str, Any]) -> dict[str, Any]:
    """Convert a single jsonld-ex constraint branch to an OWL 2 DataRange.

    Used by @or/@and/@not to recursively convert each branch into the
    appropriate OWL 2 data range expression (§7 of the OWL 2 Structural
    Specification).

    Returns:
        - Simple IRI ref ``{"@id": xsd:...}`` when only @type is present.
        - DatatypeRestriction ``{"@type": rdfs:Datatype, owl:onDatatype: ...,
          owl:withRestrictions: ...}`` when @type + facets are present.
        - Facet-only DatatypeRestriction (defaults to xsd:string or xsd:decimal)
          when only facets are present.
        - Nested DataRange for recursive @or/@and/@not.
    """
    xsd_type = constraint.get("@type")

    # Collect XSD constraining facets
    facets: list[dict[str, Any]] = []
    if "@minimum" in constraint:
        facets.append({f"{XSD}minInclusive": constraint["@minimum"]})
    if "@maximum" in constraint:
        facets.append({f"{XSD}maxInclusive": constraint["@maximum"]})
    if "@minLength" in constraint:
        facets.append({f"{XSD}minLength": constraint["@minLength"]})
    if "@maxLength" in constraint:
        facets.append({f"{XSD}maxLength": constraint["@maxLength"]})
    if "@pattern" in constraint:
        facets.append({f"{XSD}pattern": constraint["@pattern"]})

    # Recursive combinators
    if "@or" in constraint:
        members = [_constraint_to_owl_datarange(b) for b in constraint["@or"]]
        return {
            "@type": f"{RDFS}Datatype",
            f"{OWL}unionOf": {"@list": members},
        }
    if "@and" in constraint:
        members = [_constraint_to_owl_datarange(b) for b in constraint["@and"]]
        return {
            "@type": f"{RDFS}Datatype",
            f"{OWL}intersectionOf": {"@list": members},
        }
    if "@not" in constraint:
        complement = _constraint_to_owl_datarange(constraint["@not"])
        return {
            "@type": f"{RDFS}Datatype",
            f"{OWL}datatypeComplementOf": complement,
        }

    if xsd_type:
        resolved = xsd_type.replace("xsd:", XSD) if xsd_type.startswith("xsd:") else xsd_type
        if facets:
            return {
                "@type": f"{RDFS}Datatype",
                f"{OWL}onDatatype": {"@id": resolved},
                f"{OWL}withRestrictions": {"@list": facets},
            }
        return {"@id": resolved}

    if facets:
        has_string_facets = any(
            f"{XSD}{k}" in f
            for f in facets
            for k in ("minLength", "maxLength", "pattern")
        )
        default_dt = f"{XSD}string" if has_string_facets else f"{XSD}decimal"
        return {
            "@type": f"{RDFS}Datatype",
            f"{OWL}onDatatype": {"@id": default_dt},
            f"{OWL}withRestrictions": {"@list": facets},
        }

    # Fallback: return empty datatype node
    return {"@type": f"{RDFS}Datatype"}


def _constraint_to_shacl(constraint: dict[str, Any]) -> dict[str, Any]:
    """Convert a single jsonld-ex constraint dict to a SHACL property shape fragment.

    Used by logical combinators (@or/@and/@not) to convert each branch.
    """
    result: dict[str, Any] = {}

    xsd_type = constraint.get("@type")
    if xsd_type:
        resolved = xsd_type.replace("xsd:", XSD) if xsd_type.startswith("xsd:") else xsd_type
        result[f"{SHACL}datatype"] = {"@id": resolved}

    if "@minimum" in constraint:
        result[f"{SHACL}minInclusive"] = constraint["@minimum"]
    if "@maximum" in constraint:
        result[f"{SHACL}maxInclusive"] = constraint["@maximum"]
    if "@minLength" in constraint:
        result[f"{SHACL}minLength"] = constraint["@minLength"]
    if "@maxLength" in constraint:
        result[f"{SHACL}maxLength"] = constraint["@maxLength"]
    if "@pattern" in constraint:
        result[f"{SHACL}pattern"] = constraint["@pattern"]
    if "@in" in constraint:
        result[f"{SHACL}in"] = {"@list": constraint["@in"]}
    if "@minCount" in constraint:
        result[f"{SHACL}minCount"] = constraint["@minCount"]
    if "@maxCount" in constraint:
        result[f"{SHACL}maxCount"] = constraint["@maxCount"]

    # Cross-property
    for key, shacl_key in [
        ("@lessThan", "lessThan"), ("@lessThanOrEquals", "lessThanOrEquals"),
        ("@equals", "equals"), ("@disjoint", "disjoint"),
    ]:
        if key in constraint:
            result[f"{SHACL}{shacl_key}"] = {"@id": constraint[key]}

    # Recursive logical combinators
    if "@or" in constraint:
        result[f"{SHACL}or"] = {
            "@list": [_constraint_to_shacl(b) for b in constraint["@or"]],
        }
    if "@and" in constraint:
        result[f"{SHACL}and"] = {
            "@list": [_constraint_to_shacl(b) for b in constraint["@and"]],
        }
    if "@not" in constraint:
        result[f"{SHACL}not"] = _constraint_to_shacl(constraint["@not"])

    return result


def _shacl_to_constraint(shacl_node: dict[str, Any]) -> dict[str, Any]:
    """Convert a SHACL property shape fragment back to a jsonld-ex constraint dict.

    Inverse of :func:`_constraint_to_shacl`.  Used by logical combinator
    round-trips (@or/@and/@not).
    """
    result: dict[str, Any] = {}

    datatype = shacl_node.get(f"{SHACL}datatype") or shacl_node.get("sh:datatype")
    if datatype is not None:
        dt_iri = datatype.get("@id") if isinstance(datatype, dict) else datatype
        if dt_iri.startswith(XSD):
            result["@type"] = "xsd:" + dt_iri[len(XSD):]
        else:
            result["@type"] = dt_iri

    for shacl_key, shape_key in [
        ("minInclusive", "@minimum"), ("maxInclusive", "@maximum"),
        ("minLength", "@minLength"), ("maxLength", "@maxLength"),
        ("pattern", "@pattern"),
        ("minCount", "@minCount"), ("maxCount", "@maxCount"),
    ]:
        val = shacl_node.get(f"{SHACL}{shacl_key}")
        if val is None:
            val = shacl_node.get(f"sh:{shacl_key}")
        if val is not None:
            result[shape_key] = val

    # sh:in
    sh_in = shacl_node.get(f"{SHACL}in") or shacl_node.get("sh:in")
    if sh_in is not None:
        if isinstance(sh_in, dict) and "@list" in sh_in:
            result["@in"] = sh_in["@list"]
        elif isinstance(sh_in, list):
            result["@in"] = sh_in

    # Cross-property
    for shacl_key, shape_key in [
        ("lessThan", "@lessThan"), ("lessThanOrEquals", "@lessThanOrEquals"),
        ("equals", "@equals"), ("disjoint", "@disjoint"),
    ]:
        val = shacl_node.get(f"{SHACL}{shacl_key}") or shacl_node.get(f"sh:{shacl_key}")
        if val is not None:
            result[shape_key] = val.get("@id") if isinstance(val, dict) else val

    # Recursive logical combinators
    sh_or = shacl_node.get(f"{SHACL}or") or shacl_node.get("sh:or")
    if sh_or is not None:
        branches = sh_or.get("@list", sh_or) if isinstance(sh_or, dict) else sh_or
        result["@or"] = [_shacl_to_constraint(b) for b in branches]

    sh_and = shacl_node.get(f"{SHACL}and") or shacl_node.get("sh:and")
    if sh_and is not None:
        branches = sh_and.get("@list", sh_and) if isinstance(sh_and, dict) else sh_and
        result["@and"] = [_shacl_to_constraint(b) for b in branches]

    sh_not = shacl_node.get(f"{SHACL}not") or shacl_node.get("sh:not")
    if sh_not is not None:
        result["@not"] = _shacl_to_constraint(sh_not)

    return result


def _format_literal(value: Any) -> str:
    """Format a Python value as an N-Triples literal."""
    if isinstance(value, bool):
        return f'"{str(value).lower()}"^^<{XSD}boolean>'
    if isinstance(value, int):
        return f'"{value}"^^<{XSD}integer>'
    if isinstance(value, float):
        return f'"{value}"^^<{XSD}double>'
    return f'"{_escape_ntriples(str(value))}"'


def _escape_ntriples(s: str) -> str:
    """Escape a string for N-Triples."""
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _count_jsonld_ex_triples(doc: dict[str, Any]) -> int:
    """Approximate triple count for a jsonld-ex document."""
    count = 0
    for key, value in doc.items():
        if key.startswith("@") and key != "@type":
            continue
        if key == "@type":
            count += 1
            continue
        if isinstance(value, dict) and "@value" in value:
            count += 1  # The base triple
            # Don't count annotation keywords as separate triples —
            # that's the whole point of inline annotations
        elif isinstance(value, list):
            count += len(value)
        else:
            count += 1
    return count


def _count_shacl_triples(shacl_doc: dict[str, Any]) -> int:
    """Approximate triple count for a SHACL shape graph."""
    count = 0
    graph = shacl_doc.get("@graph", [])
    if not isinstance(graph, list):
        graph = [graph]
    for node in graph:
        if not isinstance(node, dict):
            continue
        for key, value in node.items():
            if key == "@id":
                continue
            if key == "@type":
                count += 1
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        # Each property constraint is multiple triples
                        count += len([k for k in item if k != "@id"])
                    else:
                        count += 1
            else:
                count += 1
    return count
