"""Parse model action payloads in JSON or Qwen's structured XML format."""

import math
import re
import xml.etree.ElementTree as ET


_XML_NUMERIC_LISTS = {"bbox_xyxy_px", "point_xy_px", "position_mm", "rotation_vector_deg"}
_XML_NUMBERS = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")


def _xml_value(value):
    value = value.strip()
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    if _XML_NUMBERS.fullmatch(value):
        number = float(value) if any(c in value for c in ".eE") else int(value)
        if isinstance(number, float) and not math.isfinite(number):
            raise ValueError("non-finite XML number")
        return number
    return value


def _xml_vector(value):
    values = [_xml_value(x) for x in re.split(r"[,\s]+", value.strip()) if x]
    if not values or any(type(x) not in (int, float) for x in values):
        raise ValueError("XML vector must contain numbers")
    return values


def _parse_action_xml(content):
    """Parse JSON-equivalent action XML, including Qwen effector attributes."""
    if len(content) > 65536 or "<!DOCTYPE" in content.upper() or "<!ENTITY" in content.upper():
        raise ValueError("XML action exceeds size limit or contains a DTD")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise ValueError("malformed XML action") from exc
    allowed = ("action", "move", "bbox", "maker_point", "finish")
    if root.tag == "answer":
        nodes = list(root)
        if len(nodes) != 1 or nodes[0].tag not in allowed:
            raise ValueError("XML response must contain exactly one action")
        root = nodes[0]
    if root.tag not in allowed:
        raise ValueError("unsupported XML action root")
    result = dict(root.attrib)
    if root.tag != "action":
        if "stage" in result:
            raise ValueError("duplicate XML stage")
        result["stage"] = root.tag
    if "stage" not in result:
        raise ValueError("XML action requires stage")
    effectors = {}
    for child in root:
        if child.tag == "effector":
            data = dict(child.attrib)
            arm = data.pop("name", data.pop("arm", None))
            if arm not in ("left", "right") or arm in effectors:
                raise ValueError("XML effectors require unique left/right names")
            for item in child:
                if item.tag in data:
                    raise ValueError("duplicate XML effector field")
                data[item.tag] = (item.text or "").strip()
            effectors[arm] = data
        elif child.tag == "effectors":
            for effector in child:
                if effector.tag not in ("left", "right") or effector.tag in effectors:
                    raise ValueError("XML effectors require unique left/right names")
                data = dict(effector.attrib)
                for item in effector:
                    if item.tag in data:
                        raise ValueError("duplicate XML effector field")
                    data[item.tag] = (item.text or "").strip()
                effectors[effector.tag] = data
        else:
            if child.tag in result:
                raise ValueError("duplicate XML action field")
            if child.tag in _XML_NUMERIC_LISTS:
                result[child.tag] = _xml_vector(child.attrib.get("value", child.text or ""))
            elif list(child):
                raise ValueError("unsupported nested XML action field")
            else:
                result[child.tag] = _xml_value(child.attrib.get("value", child.text or ""))
    for values in effectors.values():
        for key in _XML_NUMERIC_LISTS:
            if key in values and isinstance(values[key], str):
                values[key] = _xml_vector(values[key])
    if effectors:
        if "effectors" in result:
            raise ValueError("duplicate XML effectors")
        result["effectors"] = effectors
    for key in _XML_NUMERIC_LISTS:
        if key in result and isinstance(result[key], str):
            result[key] = _xml_vector(result[key])
    for key in ("stage", "observation_id", "coordinate_frame", "arm", "camera", "target", "gripper"):
        if key in result and isinstance(result[key], str):
            result[key] = result[key].strip()
    if result.get("stage") is None:
        raise ValueError("XML action requires stage")
    return result


def parse_xml_action(content):
    """Public entry point used by the harness for XML-native model replies."""
    return _parse_action_xml(content)
