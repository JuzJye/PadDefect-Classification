"""
06_visualize_comparison.py — 模型对比可视化
==========================================
读取 model_comparison.json，生成可视化 HTML 报告。

用法：python 06_visualize_comparison.py
"""

import json
import os


def generate_html(results):
    """生成模型对比可视化 HTML"""
    
    # 按 val_acc 排序
    results = sorted(results, key=lambda x: x["best_val_acc"], reverse=True)
    
    # 准备数据
    models_json = json.dumps([r["model"] for r in results], ensure_ascii=False)
    acc_json = json.dumps([r["best_val_acc"] * 100 for r in results])
    params_json = json.dumps([r["params_M"] for r in results])
    speed_json = json.dumps([r["inference_ms"] for r in results])
    
    # 准备训练曲线数据
    history_data = {}
    for r in results:
        history_data[r["model"]] = r.get("history", [])
    history_json = json.dumps(history_data, ensure_ascii=False)
    
    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>焊盘缺陷分类 · 模型横向对比</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background:#f5f5f0; color:#333; }}
.container {{ max-width:1100px; margin:0 auto; padding:24px; }}
h1 {{ font-size:24px; font-weight:600; margin-bottom:6px; color:#2F5496; }}
.subtitle {{ font-size:14px; color:#888; margin-bottom:28px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-bottom:24px; }}
.card {{ background:#fff; border-radius:12px; padding:20px; box-shadow:0 1px 3px rgba(0,0,0,0.08); }}
.card h2 {{ font-size:15px; font-weight:600; margin-bottom:14px; color:#444; }}
.full {{ grid-column:1/-1; }}

/* Leaderboard table */
.lb {{ width:100%; border-collapse:collapse; font-size:13px; }}
.lb th {{ text-align:left; padding:10px 12px; border-bottom:2px solid #e0e0e0; color:#666; font-weight:500; }}
.lb td {{ padding:10px 12px; border-bottom:1px solid #f0f0f0; }}
.lb tr:hover {{ background:#f8f8f5; }}
.rank {{ display:inline-flex; align-items:center; justify-content:center; width:24px; height:24px; border-radius:50%; font-size:12px; font-weight:600; }}
.rank-1 {{ background:#FFD700; color:#7A6200; }}
.rank-2 {{ background:#E8E8E8; color:#555; }}
.rank-3 {{ background:#FFDAB9; color:#8B5E3C; }}
.rank-n {{ background:#f0f0f0; color:#999; }}
.acc-bar {{ height:6px; border-radius:3px; background:#2F5496; display:inline-block; vertical-align:middle; margin-left:8px; }}
.tag {{ display:inline-block; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:500; }}
.tag-fast {{ background:#E2EFDA; color:#006100; }}
.tag-mid {{ background:#FFF2CC; color:#7A6200; }}
.tag-slow {{ background:#FCE4EC; color:#A32D2D; }}
.tag-light {{ background:#E6F1FB; color:#185FA5; }}
.tag-heavy {{ background:#FCE4EC; color:#A32D2D; }}

canvas {{ max-height:320px; }}
</style>
</head>
<body>
<div class="container">
  <h1>焊盘缺陷分类 · 模型横向对比报告</h1>
  <p class="subtitle">ASL + 两阶段训练 + 余弦退火 · 统一超参对比 {len(results)} 个模型</p>
  
  <div class="card full" style="margin-bottom:24px">
    <h2>排行榜</h2>
    <table class="lb">
      <thead>
        <tr>
          <th style="width:50px">排名</th>
          <th>模型</th>
          <th>Val Accuracy</th>
          <th>参数量</th>
          <th>推理耗时</th>
          <th>最优 Epoch</th>
        </tr>
      </thead>
      <tbody id="leaderboard"></tbody>
    </table>
  </div>
  
  <div class="grid">
    <div class="card">
      <h2>准确率对比</h2>
      <canvas id="accChart"></canvas>
    </div>
    <div class="card">
      <h2>效率气泡图（准确率 vs 参数量 vs 速度）</h2>
      <canvas id="bubbleChart"></canvas>
    </div>
    <div class="card full">
      <h2>训练曲线对比（Val Accuracy）</h2>
      <canvas id="curveChart"></canvas>
    </div>
  </div>
</div>

<script>
const models = {models_json};
const accs = {acc_json};
const params = {params_json};
const speeds = {speed_json};
const histories = {history_json};

// ── Leaderboard ─────────────────────────────────────────────
const tbody = document.getElementById('leaderboard');
models.forEach((m, i) => {{
  const rank = i + 1;
  const rankClass = rank <= 3 ? 'rank-' + rank : 'rank-n';
  const accWidth = Math.max(10, (accs[i] - 60) * 5);
  const speedTag = speeds[i] < 5 ? 'tag-fast' : speeds[i] < 15 ? 'tag-mid' : 'tag-slow';
  const speedLabel = speeds[i] < 5 ? '快' : speeds[i] < 15 ? '中' : '慢';
  const paramTag = params[i] < 10 ? 'tag-light' : 'tag-heavy';
  const paramLabel = params[i] < 5 ? '轻量' : params[i] < 15 ? '中等' : '重量';
  
  tbody.innerHTML += `
    <tr>
      <td><span class="rank ${{rankClass}}">${{rank}}</span></td>
      <td style="font-weight:500">${{m}}</td>
      <td>${{accs[i].toFixed(2)}}% <span class="acc-bar" style="width:${{accWidth}}px"></span></td>
      <td>${{params[i]}}M <span class="tag ${{paramTag}}">${{paramLabel}}</span></td>
      <td>${{speeds[i]}}ms <span class="tag ${{speedTag}}">${{speedLabel}}</span></td>
      <td>Epoch ${{histories[m] ? histories[m][histories[m].length-1]?.epoch || '-' : '-'}}</td>
    </tr>`;
}});

// ── Colors ──────────────────────────────────────────────────
const colors = [
  '#2F5496','#E24B4A','#1D9E75','#D85A30','#534AB7',
  '#BA7517','#D4537E','#378ADD','#639922','#888780'
];

// ── Accuracy Bar Chart ──────────────────────────────────────
new Chart(document.getElementById('accChart'), {{
  type: 'bar',
  data: {{
    labels: models,
    datasets: [{{
      data: accs,
      backgroundColor: colors.slice(0, models.length).map(c => c + '99'),
      borderColor: colors.slice(0, models.length),
      borderWidth: 1,
      borderRadius: 4,
    }}]
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      y: {{ beginAtZero: false, min: Math.max(0, Math.min(...accs) - 10), title: {{ display: true, text: 'Val Accuracy (%)' }} }},
      x: {{ ticks: {{ maxRotation: 45 }} }}
    }}
  }}
}});

// ── Bubble Chart ────────────────────────────────────────────
new Chart(document.getElementById('bubbleChart'), {{
  type: 'bubble',
  data: {{
    datasets: models.map((m, i) => ({{
      label: m,
      data: [{{ x: params[i], y: accs[i], r: Math.max(4, Math.min(20, speeds[i])) }}],
      backgroundColor: colors[i] + '88',
      borderColor: colors[i],
    }}))
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ position: 'right', labels: {{ font: {{ size: 11 }} }} }} }},
    scales: {{
      x: {{ title: {{ display: true, text: '参数量 (M)' }} }},
      y: {{ title: {{ display: true, text: 'Val Accuracy (%)' }}, min: Math.max(0, Math.min(...accs) - 10) }}
    }}
  }}
}});

// ── Training Curves ─────────────────────────────────────────
const curveDatasets = models.map((m, i) => {{
  const hist = histories[m] || [];
  return {{
    label: m,
    data: hist.map(h => ({{ x: h.epoch, y: h.val_acc * 100 }})),
    borderColor: colors[i],
    backgroundColor: 'transparent',
    borderWidth: 1.5,
    pointRadius: 0,
    tension: 0.3,
  }};
}});

new Chart(document.getElementById('curveChart'), {{
  type: 'line',
  data: {{ datasets: curveDatasets }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ position: 'top', labels: {{ font: {{ size: 11 }} }} }} }},
    scales: {{
      x: {{ type: 'linear', title: {{ display: true, text: 'Epoch' }}, min: 1 }},
      y: {{ title: {{ display: true, text: 'Val Accuracy (%)' }}, min: 50 }}
    }}
  }}
}});
</script>
</body>
</html>"""
    return html


def main():
    json_path = "model_comparison.json"
    if not os.path.exists(json_path):
        print(f"❌ 未找到 {json_path}，请先运行 05_train_contrast.py")
        return
    
    with open(json_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    
    html = generate_html(results)
    
    output_path = "model_comparison_report.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"✅ 可视化报告已生成: {output_path}")
    print(f"   用浏览器打开查看")


if __name__ == "__main__":
    main()
