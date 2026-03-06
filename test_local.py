import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from data_extractor import extract_po_data

sample = """
PO No: 300231846
Order Date: 09/02/2026
Supplier: V0003568
Buyer Name: John Smith
Email: john.smith@company.com
Payment Terms: Net 30
Freight Terms: Collect
Ship To:
BONEFISH GRILL 0706
5920 Kingstowne Town Ctr
Kingstowne VA 22315
UNITED STATES
Gross Amount: 1143.50
"""

result = extract_po_data(sample)

if "error" in result:
    print("FAILED:", result["error"])
else:
    print("[OK] Local extractor is running!")
    print("  PO            :", result.get("po"))
    print("  Buyer         :", result.get("buyerName"))
    print("  Email         :", result.get("email"))
    print("  Payment Terms :", result.get("paymentTerms"))
    print("  Freight Terms :", result.get("freightTerms"))
    print("  Total         :", result.get("overallPrice"))
    print("  Ship-to city  :", result.get("shipToAddress", {}).get("city"))
    print("  Ship-to state :", result.get("shipToAddress", {}).get("state"))
    print("  Errors        :", result["_validation"]["errors"])
    print("  Warnings      :", result["_validation"]["warnings"])
