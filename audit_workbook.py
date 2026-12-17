"""
3-Tab Audit Workbook Generator (Excel .xlsx):
- Tab 1: Calculation_Rough_Sheet (unbiased chronological observations)
- Tab 2: Parameters_Scorecard (100-pt SOP evaluation & evidence per customer)
- Tab 3: Weekday_vs_Weekend_Insights (Scenarios S1-S4 live Excel formulas)
"""
import os
import json
from datetime import datetime
from typing import List, Dict, Any
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
SUBHEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
PASS_FILL = PatternFill("solid", fgColor="E2EFDA")
FAIL_FILL = PatternFill("solid", fgColor="FCE4D6")
EXC_FILL = PatternFill("solid", fgColor="FFF2CC")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BOLD_FONT = Font(name="Calibri", size=11, bold=True)
THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)


class AuditWorkbook:
    def __init__(self, xlsx_path: str = "godseye_audit_report.xlsx", sops_path: str = "audit_sops.json"):
        self.xlsx_path = xlsx_path
        with open(sops_path, "r", encoding="utf-8") as f:
            self.sops = json.load(f)
        self.params = self.sops["parameters"]

        if os.path.exists(self.xlsx_path):
            self.wb = openpyxl.load_workbook(self.xlsx_path)
        else:
            self.wb = openpyxl.Workbook()
            self._init_sheets()
            self.save()

    def _init_sheets(self):
        # Tab 1: Calculation_Rough_Sheet
        ws1 = self.wb.active
        ws1.title = "Calculation_Rough_Sheet"
        t1_headers = [
            "Log_ID", "Timestamp", "Day_Type", "Camera", "Group_ID",
            "Customer_ID", "Zone", "Raw_Observation", "Source_Tier"
        ]
        ws1.append(t1_headers)
        self._style_header_row(ws1, len(t1_headers))
        ws1.freeze_panes = "A2"

        # Tab 2: Parameters_Scorecard
        ws2 = self.wb.create_sheet("Parameters_Scorecard")
        t2_headers = [
            "Audit_Date", "Day_Type", "Group_ID", "Customer_ID", "Duration_Mins",
            "3Min_Exception", "Total_Score_100", "Scenarios_Triggered", "Scenario_Insight"
        ]
        for p in self.params:
            t2_headers.append(f"{p['id']}_{p['name']} ({p['weight']}pt)")
            t2_headers.append(f"{p['id']}_Evidence")
        ws2.append(t2_headers)
        self._style_header_row(ws2, len(t2_headers))
        ws2.freeze_panes = "E2"

        # Tab 3: Weekday_vs_Weekend_Insights
        ws3 = self.wb.create_sheet("Weekday_vs_Weekend_Insights")
        self._build_insights_tab(ws3)

    @staticmethod
    def _style_header_row(ws, col_count: int):
        for col in range(1, col_count + 1):
            cell = ws.cell(row=1, column=col)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = THIN_BORDER
        ws.row_dimensions[1].height = 28

    def _build_insights_tab(self, ws3):
        ws3.append(["GODSEYE STORE JOURNEY: WEEKDAY vs. WEEKEND EXECUTIVE INSIGHTS", "", "", ""])
        ws3["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")
        ws3.merge_cells("A1:D1")

        ws3.append(["Metric / Scenario", "Weekday", "Weekend", "Notes / Target"])
        for col in range(1, 5):
            c = ws3.cell(row=2, column=col)
            c.fill = HEADER_FILL
            c.font = HEADER_FONT
            c.alignment = Alignment(horizontal="center", vertical="center")

        rows = [
            ("Total Audited Customers",
             '=COUNTIF(Parameters_Scorecard!B:B,"Weekday")',
             '=COUNTIF(Parameters_Scorecard!B:B,"Weekend")',
             "All non-staff entries"),
            ("3-Min Non-Mall Exceptions",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!F:F,"YES")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!F:F,"YES")',
             "Visits <= 3 mins"),
            ("Average CCTV Audit Score (/100)",
             '=IFERROR(AVERAGEIF(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!G:G),0)',
             '=IFERROR(AVERAGEIF(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!G:G),0)',
             "Target >= 80"),
            ("S1: Mattress Customers (Total)",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!H:H,"*S1*")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!H:H,"*S1*")',
             "Scenario 1"),
            ("S1: Mattress Customers >=3 Mattresses",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!H:H,"*S1*",Parameters_Scorecard!Z:Z,"PASS")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!H:H,"*S1*",Parameters_Scorecard!Z:Z,"PASS")',
             "P09 PASS count"),
            ("S2: Peak Occupancy / Multi-Customer Visits",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!H:H,"*S2*")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!H:H,"*S2*")',
             "Scenario 2"),
            ("S3: Direct Sofa Customers",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!H:H,"*S3*")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!H:H,"*S3*")',
             "Scenario 3"),
            ("S4: Chair <-> Desk Mandate Triggered",
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekday",Parameters_Scorecard!H:H,"*S4*")',
             '=COUNTIFS(Parameters_Scorecard!B:B,"Weekend",Parameters_Scorecard!H:H,"*S4*")',
             "Scenario 4"),
        ]
        for r in rows:
            ws3.append(list(r))

        for col_idx, width in enumerate([44, 18, 18, 30], start=1):
            ws3.column_dimensions[get_column_letter(col_idx)].width = width

    def log_rough_observation(
        self,
        camera: str,
        group_id: str,
        customer_id: str,
        zone: str,
        observation: str,
        source_tier: str = "CV-Local",
        timestamp: str = None,
        day_type: str = None,
    ):
        ws1 = self.wb["Calculation_Rough_Sheet"]
        now = datetime.now()
        ts = timestamp or now.strftime("%Y-%m-%d %H:%M:%S")
        dt = day_type or ("Weekend" if now.weekday() >= 5 else "Weekday")
        log_id = ws1.max_row
        ws1.append([log_id, ts, dt, camera, group_id, customer_id, zone, observation, source_tier])
        self.save()

    def log_parameter_scorecard(
        self,
        customer_id: str,
        group_id: str,
        day_type: str,
        duration_minutes: float,
        eval_result: Dict[str, Any],
    ):
        ws2 = self.wb["Parameters_Scorecard"]
        audit_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        is_exc = eval_result.get("is_3min_exception", duration_minutes <= 3.0)
        scenarios = ", ".join(eval_result.get("scenarios_triggered", []))
        insight = eval_result.get("scenario_notes", "")
        param_results = eval_result.get("parameter_results", {})

        total_score = 0
        param_cells = []
        for p in self.params:
            pid = p["id"]
            weight = p["weight"]
            res = param_results.get(pid, {})
            status = str(res.get("status", "FAIL")).upper()
            evidence = res.get("evidence", "Not observed in Tab 1")
            if status == "PASS":
                total_score += weight
            param_cells.extend([status, evidence])

        row_data = [
            audit_date,
            day_type,
            group_id,
            customer_id,
            round(duration_minutes, 2),
            "YES" if is_exc else "NO",
            total_score,
            scenarios,
            insight,
        ] + param_cells

        ws2.append(row_data)
        row_idx = ws2.max_row

        # Color-code exception & PASS/FAIL cells
        exc_cell = ws2.cell(row=row_idx, column=6)
        if is_exc:
            exc_cell.fill = EXC_FILL
        for i in range(len(self.params)):
            status_col = 10 + i * 2
            c = ws2.cell(row=row_idx, column=status_col)
            c.fill = PASS_FILL if c.value == "PASS" else FAIL_FILL
            c.alignment = Alignment(horizontal="center")

        self.save()

    def save(self):
        self.wb.save(self.xlsx_path)
