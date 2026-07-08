"""
Entry point - Run whole due dilligence pipeline
"""

from graph import build_graph

if __name__ == "__main__":
    app = build_graph()

    result = app.invoke({
        "company": "Systems Limited",
        "risk_analysis": "",
        "growth_analysis": "",
        "final_summary": "",
    })

    print("\n" + "=" * 70)
    print("RISK ANALYSIS")
    print("=" * 70)
    print(result["risk_analysis"])

    print("\n" + "=" * 70)
    print("GROWTH ANALYSIS")
    print("=" * 70)
    print(result["growth_analysis"])

    print("\n" + "=" * 70)
    print("EXECUTIVE SUMMARY")
    print("=" * 70)
    print(result["final_summary"])