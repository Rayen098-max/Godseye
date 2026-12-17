"""
Store-by-Store Geometry & CRE Suit Manager (geometry_sheet.xlsx):
- One dedicated Excel tab per store (e.g., 'Andheri_Lux').
- Stores pre-mapped Door polygons, Product/Zone polygons, and CRE/Salesperson suit HSV signatures.
- Eliminates the need for AI to guess store layouts.
"""
import os
import json
from typing import Dict, List, Any, Optional
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

GEOMETRY_XLSX = "geometry_sheet.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

HEADERS = [
    "Store_Name",
    "Camera",
    "Element_Type",      # DOOR | ZONE | CRE_SUIT
    "Element_Name",      # e.g. Door_Entrance, Sleep_Lab, Mattress_1, CRE_Black_Polo
    "Polygon_Norm_Coords",  # JSON list of [x, y] normalized 0..1
    "CRE_HSV_Signature",    # JSON list of floats (torso HSV histogram) if CRE_SUIT
    "Notes",
]


class GeometrySheetManager:
    def __init__(self, xlsx_path: str = GEOMETRY_XLSX):
        self.xlsx_path = xlsx_path
        if os.path.exists(self.xlsx_path):
            self.wb = openpyxl.load_workbook(self.xlsx_path)
        else:
            self.wb = openpyxl.Workbook()
            # Rename default sheet to a template/index or first store
            ws = self.wb.active
            ws.title = "Andheri_Lux"
            self._init_tab_headers(ws)
            self.save()

    @staticmethod
    def _init_tab_headers(ws):
        ws.append(HEADERS)
        for col in range(1, len(HEADERS) + 1):
            c = ws.cell(row=1, column=col)
            c.fill = HEADER_FILL
            c.font = HEADER_FONT
            c.alignment = Alignment(horizontal="center", vertical="center")
        ws.freeze_panes = "A2"

    def ensure_store_tab(self, store_name: str):
        safe_name = store_name[:31]  # Excel sheet name limit
        if safe_name not in self.wb.sheetnames:
            ws = self.wb.create_sheet(safe_name)
            self._init_tab_headers(ws)
            self.save()
        return self.wb[safe_name]

    def upsert_element(
        self,
        store_name: str,
        camera: str,
        element_type: str,
        element_name: str,
        polygon_coords: Optional[List[List[float]]] = None,
        cre_hsv_sig: Optional[List[float]] = None,
        notes: str = "",
    ):
        ws = self.ensure_store_tab(store_name)
        poly_json = json.dumps(polygon_coords or [])
        hsv_json = json.dumps([round(float(x), 5) for x in cre_hsv_sig]) if cre_hsv_sig is not None else "[]"

        # Update existing row if (Camera, Element_Type, Element_Name) matches
        for row_idx in range(2, ws.max_row + 1):
            if (
                ws.cell(row=row_idx, column=2).value == camera
                and ws.cell(row=row_idx, column=3).value == element_type
                and ws.cell(row=row_idx, column=4).value == element_name
            ):
                ws.cell(row=row_idx, column=5).value = poly_json
                ws.cell(row=row_idx, column=6).value = hsv_json
                ws.cell(row=row_idx, column=7).value = notes
                self.save()
                return

        ws.append([store_name, camera, element_type, element_name, poly_json, hsv_json, notes])
        self.save()

    def load_store_geometry(self, store_name: str) -> Dict[str, Any]:
        """
        Returns structured geometry for a store:
        {
          "doors": {cam_name: {door_name: [[x,y], ...]}},
          "zones": {cam_name: {zone_name: [[x,y], ...]}},
          "cre_suits": [{"name": str, "hist": np.ndarray, "notes": str}]
        }
        """
        safe_name = store_name[:31]
        if safe_name not in self.wb.sheetnames:
            raise ValueError(f"Store tab '{safe_name}' not found in {self.xlsx_path}. Run store_calibrator.py first.")

        ws = self.wb[safe_name]
        doors: Dict[str, Dict[str, List[List[float]]]] = {}
        zones: Dict[str, Dict[str, List[List[float]]]] = {}
        cre_suits: List[Dict[str, Any]] = []

        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or not row[2]:
                continue
            _, cam, etype, ename, poly_json, hsv_json, notes = row[:7]
            poly = json.loads(poly_json) if poly_json else []
            if etype == "DOOR" and poly:
                doors.setdefault(cam, {})[ename] = poly
            elif etype == "ZONE" and poly:
                zones.setdefault(cam, {})[ename] = poly
            elif etype == "CRE_SUIT" and hsv_json:
                vec = np.array(json.loads(hsv_json), dtype=np.float32)
                if vec.size > 0:
                    cre_suits.append({"name": ename, "hist": vec, "notes": notes or ""})

        return {"doors": doors, "zones": zones, "cre_suits": cre_suits}

    def save(self):
        self.wb.save(self.xlsx_path)
