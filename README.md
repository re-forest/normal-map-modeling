# Normal Map Modeling · 1.0.0

以正交相機法線辨認稜谷、遮擋和曲面起伏，協助規劃模型的控制線，並從同視角比較幾何法線與平滑法線。適用於髮束、臉部、衣物、硬表面和其他有參考圖的部件。

A self-contained Codex skill for orthographic camera-space normal analysis. Trace ridges and valleys, check occlusion, recover relative relief, and compare geometric and shading normals. Instructions are in Traditional Chinese. Command help is in English. No network service, trained model or reference artwork is required.

## 安裝與呼叫

1. 解開壓縮檔，將整個 `normal-map-modeling` 資料夾放到專案的 `.agents/skills/`，或個人技能目錄。確認 `normal-map-modeling/SKILL.md` 直接位於技能根目錄。避免同時放置兩份同名技能。
2. 開啟新工作階段，輸入 `$normal-map-modeling` 和任務。可用文字方法判讀，只有執行影像分析才需要 Python。腳本也可以直接在命令列使用。
3. 影像分析使用 Python 3.10 以上、NumPy、Pillow。可在獨立環境從技能目錄執行 `python -m pip install -r requirements.txt`。僅 `capture.py` 需要 Blender，使用內建 Python。測試環境為 Python 3.12.10、NumPy 2.3.5、Pillow 12.0.0 與 Blender 5.3.0。

## 先試一個例子

在可寫的技能副本目錄執行下列命令，輸出目錄須不存在。它會製作一張左側凸起、右側凹下的合成面，以及一個缺右槽的比較樣本。

```sh
python scripts/demo.py --out sample
python scripts/review.py --reference sample/normal.png --geometry sample/geometry.png --shading sample/shading.png --ref-mask sample/mask.png --model-mask sample/model.png --green up --region 102 28 28 40 --pick 115 48 --out comparison
```

打開 `comparison/overview.png`。原件右上角應比比較樣本多 247 個像素。其餘步驟及預期量測見[完整範例](references/example.md)，操作選擇見[技能入口](SKILL.md)。

## 可以直接這樣下指令

- `$normal-map-modeling 只用指定的正面和側面法線，找出髮束裡有連續起伏的區段，標出遮擋疑點，先不要改模型。`
- `$normal-map-modeling 依照這些彩圖、遮罩和正交法線，規劃護甲控制環。分清淺槽與疊片，保留扣件間隙。`
- `$normal-map-modeling 比較兩版袖口的幾何與平滑法線，指出哪裡需要改形、哪裡應先查著色。`

## 輸入與限制

使用同相機、已對位的 RGB8 法線與灰階黑白遮罩 PNG。綠通道方向須明確。深度可省略。單張法線只能約束可見表面的朝向與相對起伏。一般材質用切線空間法線和透視影像不能直接代入。積分工具每張上限 400 萬像素，大圖可在原解析度分區。Blender 工具讀取求值後的不透明網格，未模擬材質透明與凹凸。各工具以新目錄輸出，未內建網路呼叫或自動改模功能。

輸出可能包含你的來源雜湊、物件名稱、相機資料及幾何量測。對外分享報告前請自行檢視。發布包僅含文件、原始碼及依賴清單，合成資料在本機產生。
