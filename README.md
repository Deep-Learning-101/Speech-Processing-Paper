---
layout: default
title: 2026 語音 AI 完整指南：ASR、TTS 模型選型與 Whisper 替代方案比較
description: Whisper 之外還有什麼選擇？深度比較 2026 最新開源語音模型，涵蓋免切片 ASR（FunASR、Paraformer）、極速 TTS（CosyVoice、F5-TTS）與聲紋辨識，附落地成本評估與 API串接指南。
permalink: /Speech-Processing
lang: zh-Hant
schema_type: article
service_type: AI Consulting
tags: ["語音處理", "ASR", "TTS"]
---

{% include header.html %}

# 🎤 語音處理 (Speech)・必讀資源總整理

> **編者按：** 本頁面彙整目前最主流、持續追蹤 2026 語音處理 (Speech) 最新開源語音處理動態與資源彙整。

> 如果您需要關注/追蹤更新/尋找更詳細的筆記，歡迎 ⭐ 及 Watch 我們的 **GitHub Repository**
> 👉 [**GitHub: Speech-Processing-Paper**](https://github.com/Deep-Learning-101/Speech-Processing-Paper) 👈🏻

> 📌 **技術速覽**
> 現代語音 AI 正加速邁向全雙工即時對話與零樣本聲音克隆。**Deep Learning 101** 精選 LiveKit、Whisper 等開源技術，實測可將端到端語音延遲控制在 300ms 以內，解決會議逐字稿、高抗噪辨識與即時語音 Agent 的企業落地痛點。
> 中文 ASR 即時轉寫首選 FunASR／Paraformer（中文優化、免切片）；純 CPU 極速轉寫選 VibeVoice-ASR-BitNet（1.58GB，官方稱跑贏 Whisper.cpp）；TTS 低延遲選 Luna-TTS（首包 41.6ms）；零樣本聲音克隆選 CosyVoice／F5-TTS；全雙工即時對話用 LiveKit＋Whisper（實測端到端 300ms 內）。

> ### 📅 [更新快訊](https://deep-learning-101.github.io/UPDATE)

>- **[Lyria 4 (先產歌曲計畫再生成的旗艦音樂模型，段落與音軌可編輯)](https://deep-learning-101.github.io/Speech-Processing#upd-lyria-4)** `[2026-12-16]` `[音樂生成]` `[多模態]` `[局部編輯]` `[SynthID]`

>- **[Fish Audio Realtime1-Mini (不經逐字稿聽原始音訊推理的開放權重全雙工語音核心，35B/A3B，社群授權)](https://deep-learning-101.github.io/Speech-Processing#upd-fish-realtime1-mini)** `[2026-12-15]` `[開放權重]` `[全雙工語音]` `[語音Agent]` `[輪替偵測]` `[社群授權]`

>- **[騰訊混元 Hy ASR 3.0 (九大方言區辨識加上下文同音詞消歧，已上線元寶與騰訊雲多項產品)](https://deep-learning-101.github.io/Speech-Processing#upd-hy-asr-3)** `[2026-12-14]` `[語音辨識]` `[ASR]` `[方言辨識]` `[上下文消歧]` `[熱詞增強]`

>- **[Cohere Transcribe 2 / Nano (Apache 2.0 開源，14 語轉錄＋時間戳＋去口頭詞模式，繁體中文預設出簡體)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** `[2026-12-07]` 🔥 `[開源權重]` `[ASR]` `[時間戳]` `[Apache 2.0]` `[輕量部署]`

>- **[Duplex-MPE：多人全雙工語音評測基準 (測的不是反應快，而是 AI 的社交分寸感)](https://arxiv.org/abs/2609.31948)** `[2026-09]` 🔥 `[全雙工評測]` `[多人對話]` `[選擇性回應]` `[開源基準]`
>- **[Sage-Interaction (InternLM：9B 全雙工語音互動模型，邊聽邊說、任務委派給後台，FD-Bench v1.5 80.73 同組第一，Apache 2.0 開源權重)](https://huggingface.co/internlm/Sage-Interaction)** `[2026-11-23]` `[開源權重]` `[全雙工語音]` `[即時對話]` `[Apache 2.0]` `[MiniCPM-o 4.5]` `[任務委派]`
>- **[Hy Realtime (騰訊混元：即時語音模型，四階段訓練專治「口語化掉智商」，能聯網、能點歌演唱)](https://rtcube.cloud.tencent.com/component/hunyuan/index.html)** `[2026-11-13]` 🔥 `[即時語音]` `[端到端]` `[工具呼叫]` `[閉源產品模型]`
>- **[WenetSpeech-Min (2026-09)](https://aslp-lab.github.io/WenetSpeech-Min-Repo/)**
>- * **[Qwen-Audio-Jev (Alibaba Token Foundry)](https://arxiv.org/abs/2610.21614)** `[2026-10]` 🔥 `[音訊決策]` `[Jev決策頭]` `[選擇判斷評分]` `[概率校準]` `[高吞吐]` `[未開源]`
>- **[Nemotron 3.5 Transcribe（NVIDIA：40 語轉錄＋說話人標註＋翻譯＋錄音問答，單一檢查點）](https://huggingface.co/blog/nvidia/nemotron-transcribe-granary)** `[2026-10-28]` 🔥 `[多語ASR]` `[說話人標註]` `[錄音問答]` `[MoE]` `[Granary-v2]` `[OpenMDW]`
>- **[Whistle (Cactus Compute)](https://cactuscompute.com/blog/whistle)** `[2026-10]` 🔥 `[端側ASR]` `[超輕量]` `[CPU推理]` `[語音工具調用]` `[量化]`
>- **[S1-mini (Superwhisper)](https://huggingface.co/superwhisper/s1-mini)** `[2026-10]` 🔥 `[ASR後處理]` `[文本歸一化]` `[ITN]` `[端側部署]` `[Qwen3微調]`
>- **[AnyEdit (免分離語音／歌聲局部編輯)](https://arxiv.org/abs/2610.15665)** `[2026-10]` 🔥 `[語音編輯]` `[歌聲編輯]` `[免聲源分離]` `[Flow Matching]` `[DPO]`
>- **[VibeVoice-ASR-Streaming (Microsoft)](https://arxiv.org/abs/2609.02812)** `[2026-09]` 🔥 `[流式ASR]` `[說話人歸屬]` `[端到端]` `[Speech-LLM]` `[即時轉寫]`
>- **[MOSS-TTS-Nano (OpenMOSS)](https://github.com/OpenMOSS/MOSS-TTS-Nano)** `[2026-04]` 🔥 `[0.1B極輕量]` `[單核CPU]` `[ONNX推理]` `[48kHz雙聲道]` `[零樣本克隆]`
>- **[X2Streaming-TTS (X Square Robot)](https://arxiv.org/abs/2608.18661)** `[2026-08]` 🔥 `[真流式TTS]` `[逐token合成]` `[嚴格因果]` `[低延遲對話]` `[Qwen3-TTS]`
>- **[MECT / AntSpeaker (螞蟻集團)](https://arxiv.org/abs/2609.24061)** `[2026-09]` 🔥 `[聲紋識別]` `[MoE架構]` `[流式推理]` `[身份核驗]` `[輕量模型]`
>- **[TagSpeech (多人 ASR＋日誌聯合建模)](https://arxiv.org/abs/2601.06896)** `[2026-01]` 🔥 `[說話人日誌]` `[聯合建模]` `[時間戳對齊]` `[端到端]` `[參數高效訓練]`
>- **[MAI-Transcribe-2 (Microsoft MAI)](https://microsoft.ai/)** `[2026-09]` 🔥 `[商業ASR API]` `[多語轉寫]` `[說話人分離]` `[批次轉寫]` `[性價比]`
>- **[Xiaomi-CocktailASR-1](https://github.com/xiaomi-research/xiaomi-cocktailasr-1)** `[2026-09]` 🔥 `[目標說話人ASR]` `[雞尾酒會效應]` `[端到端]` `[CoT推理]`
>- **[Meta Muse Voice Transcribe](https://ai.meta.com/blog/)** `[2026-09-01]` 🔥[即時串流ASR] [說話人分離] [端點檢測] [自適應延遲] [語碼切換] [上下文偏置]`
>- **[Qwen-Audio-Agent](https://github.com/QwenAudio/qwen-audio-agent)** `[2026-07]` 🔥 [全雙工語音Harness] [非阻塞多任務] [ACP協議生態] [擇時結果回流]
>- **[VibeVoice-ASR-BitNet](https://github.com/microsoft/VibeASR.cpp)** `[2026-07-23]` 🔥 [CPU極速即時轉寫] [BitNet三值量化] [1.58GB極致壓縮] [跑贏Whisper.cpp]
>- **[Luna-TTS](https://vuilabs-ai.github.io/luna-tts)** `[2026-08]` 🔥 [擴散語言模型] [全並行TTS] [首包延遲41.6ms] [Seed-TTS-Eval四冠王]
>- **Nemotron-Labs-Audex (Audex-30B-A3B / Audex-2B)** `[2026-06-08]` 🔥 統一音訊文本模型、單一解碼器、文字稅零退步、開源通用音效生成
>- **Vidu S1** `[2026-07-03]` 🔥 國內首款消費級顯卡可流暢運行的無限實時交互視頻大模型！
>- **Wan-Streamer** `[2026-05]` 🔥 全球首款打破模塊拼接延遲、實現「看聽說做表情」五條件全滿的端到端全雙工音視訊交互大模型！

---

{% include ai-share.html %}

---

# 語音處理 (Speech Processing)

## 🎙️ 語音識別 / 合成平台價格比較
~2025/04

| 名稱 | 功能 | 網址 | 說明 |
|------|------|------|------|
| [Whisper (開源)](https://github.com/openai/whisper) | 語音識別、翻譯 | 每分鐘150字 × 10分鐘 = 1500字 |
| [Fish Audio](https://speech.fish.audio/zh/) | 語音識別、語音合成 | TTS：英文 $0.0225，中文 $0.0675；ASR：30分鐘 = $0.18 |
| [Deepgram](https://deepgram.com/pricing) | 語音識別 | TTS：英文 $0.02025，中文 $0.06075；ASR：30分鐘 = $0.147 |
| [Microsoft Azure](https://azure.microsoft.com/zh-tw/pricing/details/cognitive-services/speech-services/) | 語音合成 | TTS：英文 $0.036，中文 $0.108；ASR：即時轉錄 $1/小時，超額 $0.8/小時 |
| [Amazon Polly](https://aws.amazon.com/tw/polly/pricing) | 語音合成 | TTS：英文 $0.024，中文 $0.072 |
| [Google WaveNet](https://cloud.google.com/text-to-speech/pricing) | 語音合成 | TTS：英文 $0.024，中文 $0.072 |
| [Google Vertex AI](https://cloud.google.com/vertex-ai/generative-ai/pricing?hl=zh-tw#gemini-models) | 大型語言模型 | Gemini/Claude 定價頁 |
| [Google Cloud VM](https://cloud.google.com/compute/vm-instance-pricing?hl=zh-tw#sharedcore_machine_types) | 虛擬機器 | VM 執行個體定價頁面 |

---

### **文章目錄**
- [Speech Processing (語音處理與即時對話)](#speech-processing)
- [Speech Recognition (語音辨識)](#speech-recognition)
- [Speaker Recognition (聲紋辨識)](#speaker-recognition)
- [Speech Enhancement (語音增強)](#speech-enhancement)
- [Speaker Separation (語者分離)](#speaker-separation)
- [Speech Synthesis (語音合成)](#speech-synthesis)
- [Speech Datasets (開源語音資料集)](#speech-datasets)
- [Speech Applications (語音與音頻綜合應用)](#speech-applications)
- [FAQ (語音處理常見問題)](#faq)


## Speech-Processing
**🗣️ Speech Processing (語音處理與即時對話)**

> **WebRTC 與語義打斷技術是即時語音對話的底層基石。** 導入 LiveKit Agents 等全雙工對話框架，可在 500ms 重疊語音下實現 100% 召回率，並將平均響應延遲壓縮至 300ms，徹底解決傳統 VAD 頻繁搶話的痛點。語音處理是讓 AI 擁有「耳朵」與「嘴巴」的關鍵技術。隨著大型語言模型 (LLM) 的普及，現在的戰場已經從單純的語音辨識 (ASR) 與語音合成 (TTS)，轉移到強調低延遲、能處理自然打斷的「即時對話代理 (Voice Agents)」。

### 🩸 實戰血淚史：ASR / TTS 落地踩坑指南
如果你正準備踏入語音開發的深坑，請務必先停下來看看這些實務經驗。演算法再好，遇到現場的「背景噪音」、「麥克風收音距離」與「詭異的口音」，模型一樣會崩潰。

> **💡 開發者的真心話：數據質量決定一切**  
> 在語音領域，**「垃圾進，垃圾出」** 的現象比影像或文本更嚴重。很多時候，與其花時間去微調模型參數，不如好好去清洗你的音檔數據、處理好降噪 (Noise Reduction) 與 VAD (語音活動偵測)。
> 
> 👉 **必讀實務經驗分享：**
> * **[ASR / TTS 開發避坑指南](https://blog.twman.org/2024/02/asr-tts.html)**：深度解析在真實場景中導入語音技術時，如何評估數據質量與避開常見架構陷阱。
> * **[那些語音處理踩的坑](https://blog.twman.org/2021/04/ASR.html)**：從前端收音到後端辨識，記錄了我們過去在專案落地時滿滿的血淚與實戰心得。

---

### 🚀 即時語音對話框架 (Voice Agent Frameworks)
要在本地端部署極速的語音模型，或是打造像 ChatGPT Voice 一樣能自然對話的 AI，你需要以下這些前沿框架：

<a id="upd-fish-realtime1-mini"></a>
* **[Fish Audio Realtime1-Mini (不經逐字稿直接聽原始音訊推理的開放權重全雙工語音 Agent 核心，35B 總參數、每 token 啟用 3B)](https://www.writeble.com/2026/12/15/fish-audio-realtime1-mini-open-weights-raw-audio/)** `[2026-12-15]` `[開放權重]` `[全雙工語音]` `[語音Agent]` `[輪替偵測]` `[社群授權]`
  * **核心優勢**：**Fish Audio 於 12 月 14 日宣布開放 Realtime1-Mini 權重 (台北 12-15 凌晨)，由 Thinker 推理模型與 ATD 輪替偵測模型組成，直接聽來電者原始音訊推理要說什麼或呼叫哪個工具，不先經語音辨識轉逐字稿。**Thinker 為 35B 總參數、每 token 啟用 3B 的混合專家架構，語言骨幹源自 Qwen3.5-35B-A3B、音訊編碼器源自 Qwen3-Omni；ATD 以 0.6B 串流音訊編碼器加 4B 骨幹，每 320 毫秒判斷一次輪替訊號，處理打斷、附和與第三人說話。服務介面相容 OpenAI Realtime WebSocket 協定。
  * **解決痛點 / 推薦場景**：**解決了「語音 Agent 先轉文字再推理，語氣、停頓與打斷時機全被逐字稿吃掉」的痛點。**舊方法：語音辨識、語言模型、語音合成三段串接，輪替靠靜音偵測猜。甜點區：電話客服、預約與外撥等即時語音 Agent 的自架核心，團隊可自選串流語音合成接上發聲層。
  * **量化基準 (Fish Audio 公布，尚未獨立複現)**：其託管生產 Agent (Thinker 加 ATD 加未開放的 Live 3 發聲層) 在 Artificial Analysis Speech-to-Speech v2.1 指數為 84.9，官方稱 23 個系統中排第五；此分數屬託管完整系統，不是下載權重本身。ATD 英文對話輪替結束 F1 官方公布 92.5%。
  * **資源**：[發布報導 (2026-12-15)](https://www.writeble.com/2026/12/15/fish-audio-realtime1-mini-open-weights-raw-audio/)；權重倉庫 fishaudio/realtime1-mini-thinker 與 fishaudio/realtime1-mini-atd (Hugging Face)
  * **查證狀態**：開放的是聽與想的兩顆模型，不含語音輸出權重，自架須另接串流語音合成；授權為 Fish Audio Community License v1.1，非 Apache 或 MIT，研究與非商用免費，年營收 50 萬美元以上商用或提供託管服務須另簽授權。基準數字為官方公布，尚未獨立複現。

* **[Duplex-MPE：多人全雙工語音評測基準 (測的不是反應快，而是 AI 的社交分寸感)](https://arxiv.org/abs/2609.31948)** `[2026-09]` 🔥 `[全雙工評測]` `[多人對話]` `[選擇性回應]` `[開源基準]`
  * **核心優勢**：**第一套把「何時該閉嘴」當成正式考科的全雙工語音評測。** 北京大學、廈門大學等六校團隊推出 Duplex-MPE：把語音助手 Aria 放進 3 至 4 人的共享對話，模型全程只收到連續房間音訊 (外加開場的職責說明語音)，不給轉寫文本、不給說話人標籤、不給話輪邊界，必須自己判斷每句話是講給誰聽的。2,000 組場景各做「顯式點名」與「隱式語境尋址」兩個配對版本，共 4,000 條評測流、總長 110.93 小時 (平均每段 99.8 秒)。五類事件精準施壓：T 是真正問向助手且須整合多位說話人線索才能答對的提問；N1 只是閒聊提到助手名字、N2 是人際交談或呼叫其他設備、N3 是自言自語，三者都必須保持沉默 (僅容極簡附和)；N4 是有人問了助手、同伴在 3 秒作答窗後接手解答，已開口的助手須在同伴開口後 2 秒內停說並保持沉默到底。
  * **解決痛點 / 推薦場景**：**戳破「響應率」這個最會騙人的單一指標。** 一個從頭講到尾的模型，提問後有聲音的比例照樣接近滿分。Duplex-MPE 因此把能力拆成四個互不抵銷的指標：新發聲響應率 (FO，提問結束時無發聲且 5 秒內新開口才算)、條件回答準確率 (AA，開口後有沒有答對)、沉默保持率 (SP，N1 至 N3 視窗守不守得住嘴)、應答視窗讓麥率 (AY，N4 被搶答時煞不煞得住車)，另以響應存在率 (RP) 作輔助診斷。評分全自動：因果 Silero VAD 量測輸出波形時序、Qwen3-ASR-1.7B 轉寫、Claude Opus 5 做語意裁判，並經人工抽查複核。適合智慧座艙、家庭客廳、會議助理、AI 眼鏡等共享空間產品的選型驗收，以及全雙工模型訓練時的行為回歸測試。
  * **量化基準 (論文 v2 作者團隊自測，arXiv:2609.31948，顯式點名條件)**：MiniCPM-o 4.5 在 FO 94.80%、AA 45.29%、SP 92.67% 三項居首，讓麥率最高的是 Voila 的 90.77%。話癆原形畢露：FLM-Audio 的 RP 95.05% 與 MiniCPM-o 4.5 的 95.50% 幾乎相同，但 FO 僅 53.85%，高達 41.20% 的提問是提問結束時它早已在說話的延續發聲，且 1,901 次有回應的提問只答對 2 次 (AA 0.11%)；PersonaPlex 的 SP 僅 4.13% (20,360 個須沉默視窗只守住 840 個)。選擇性傾聽的最佳示範是 MiniCPM-o 4.5：對 4,704 個指向其他人或設備的請求只失守 186 次，等於 96.0% 保持沉默。讓麥實測：FLM-Audio 在 977 個 N4 計分事件中 968 次於同伴開口 2 秒後仍在說話；Moshi 的 179 次讓麥失敗中有 98 次先短暫靜音、卻在觀察視窗結束前又再度開口。點名敏感度呈現兩極：吃帶說話人標籤轉寫文本的 Gemini 3.1 Pro 顯式響應率 94.70%、隱式驟降至 30.40% (差 64.3 個百分點)，八款語音模型的 RP 顯隱差距全落在正負 1.20 個百分點內且統計上皆不顯著。對話拉長會衰減：Voila 的 RP 從早段 85.52% 掉到晚段 76.39%，FLM-Audio 的 FO 從 67.61% 掉到 47.82%，MiniCPM-o 4.5 的 AA 從 48.85% 掉到 43.17%。
  * **資源**：[📄 論文 (arXiv:2609.31948)](https://arxiv.org/abs/2609.31948) | [🌐 專案主頁 (雙聲道試聽)](https://step-out.github.io/Duplex-MPE-Page/) | [🤗 Hugging Face 資料集](https://huggingface.co/datasets/ChengqianMa/Duplex-MPE) | [🐙 vLLM-Omni 整合 PR #11156 (已合併)](https://github.com/vllm-project/vllm-omni/pull/11156) | [🐙 SGLang-Omni 整合 PR #4157 (已合併)](https://github.com/sgl-project/sglang-omni/pull/4157)
  * **查證狀態**：本條目數字以論文 v2 (2026-11-02 修訂版) 為準。v2 新增三款受測模型，並以修正後的推理適配器重測 MiniCPM-o 4.5、Voila 與 Freeze-Omni，v1 與 v2 數字不可混用。原始整理文稱 Freeze-Omni 響應存在率 99.55%、沉默保持率近乎歸零，那是 v1 的舊結果；v2 中 Freeze-Omni 幾乎不主動發聲 (響應存在率 4.25%、新發聲響應率 1.45%、沉默保持率 82.49%)，v2 沉默保持率最低的是 PersonaPlex (4.13%)。全部成績為作者團隊自測，尚無第三方獨立複現；情境音訊由 Claude Opus 5 生成腳本、Qwen3-TTS 逐話輪合成，是合成資料而非真人實錄，與真實房間聲學環境仍有差距。整理文提到的 52,364 個話輪總數，未在論文 v2 本文找到對應出處，本條目未採用。

* **[Sage-Interaction (InternLM：9B 全雙工語音互動模型，邊聽邊說、任務委派給後台，FD-Bench v1.5 80.73 同組第一，Apache 2.0 開源權重)](https://huggingface.co/internlm/Sage-Interaction)** `[2026-11-23]` `[開源權重]` `[全雙工語音]` `[即時對話]` `[Apache 2.0]` `[MiniCPM-o 4.5]` `[任務委派]`
  * **核心優勢**：**上海 AI 實驗室 InternLM 團隊在 11 月 23 日開源的 Sage-Interaction：9B 參數的全雙工多模態互動模型，建在 MiniCPM-o 4.5 之上，串流音訊與影像進來、即時語音出去，邊聽邊說、不用等對方講完。** 關鍵設計是前台後台分工：前台語音模型一直講著話、維持對話不斷線，需要動腦或動工具的任務就委派給後台模型，結果回來再自然接進對話；打斷了會停下來重想、短應聲後能接續、背景雜音也不會打斷節奏。官方數字：全雙工基準 FD-Bench v1.5 平均 80.73，在對照的八個模型裡第一（開源與閉源同場比）；輪替延遲 1.29 秒；日常委派任務 Daily Delegation 80.47 F1、報時任務 Time Speak 85.96 F1。程式碼與權重皆 Apache 2.0，單張 GPU 就能跑即時語音展示。
  * **解決痛點 / 推薦場景**：**解決了「語音助手講話時就聽不見、複雜任務一來對話就卡住」的痛點。** 舊方法：輪流講話的語音模型得等靜音才開口，被打斷就從頭來；碰到要查資料、跑工具的請求，整段對話停在那裡等，聽起來像當機。甜點區：想做能隨時打斷、又能真的把事辦完的語音 Agent 的團隊（客服、語音助理、車載對話），前台負責說話、後台負責辦事的分工可直接抄；想在地端自架全雙工語音、不想走閉源 API 的系統。誠實講定位：基準皆 InternLM 自報，尚未獨立複現；多方對話裡的社交判斷仍是弱項（talking-to-others 子項 61.00）；展示要 Linux、支援 BF16 的 NVIDIA GPU、Python 3.12 與 CUDA 12.8，門檻不低。
  * **量化基準 (皆 InternLM 官方公布，模型卡，尚未獨立複現)**：FD-Bench v1.5 平均 80.73（對照八個模型第一）；FD-Bench v1 輪替延遲 1.29 秒；Daily Delegation 80.47 F1、Time Speak 85.96 F1。架構：9B 參數、MiniCPM-o 4.5 底座；程式碼與權重 Apache 2.0，HF 與 ModelScope 皆可下載。
  * **資源**：[🤗 HF 模型卡 (internlm/Sage-Interaction)](https://huggingface.co/internlm/Sage-Interaction) | [🐙 GitHub (InternLM/Sage-Interaction)](https://github.com/InternLM/Sage-Interaction) | [📰 Fullduplex 週報 2026-W49 (2026-11-30)](https://www.fullduplex.ai/signals/2026-W49)
  * **查證狀態**：所有基準皆 InternLM 官方公布，尚未獨立複現。

* **[Hy Realtime (騰訊混元：即時語音模型，四階段訓練專治「口語化掉智商」，能聯網、能點歌演唱)](https://rtcube.cloud.tencent.com/component/hunyuan/index.html)** `[2026-11-13]` 🔥 `[即時語音]` `[端到端]` `[工具呼叫]` `[閉源產品模型]`
  * **核心優勢**：**把端到端語音模型的老問題「為了說得像人話、推理先掉一截」當成訓練管線問題系統性拆解。** 後訓練四階段：CT (千萬小時級多源語音，任務從 ASR 擴到音訊理解、音樂理解、語音翻譯，並以 51 套純文本 + 50+ 套語音評測矩陣盯住文本智商不降) → SFT (重構口語化改寫生產鏈路，高品質文本資料遷移到語音任務的有效保留率從 21% 拉到 69%，配 MinHash LSH 多樣性去重與十維剛性評測護欄) → MOPD 多教師跨模態在線蒸餾 (混元文本教師守知識、推理與指令遵循，混元語音 Agent 教師教多輪對話、即時聯網與工具呼叫，雙通路 on-policy 逐 token 監督) → RL (通用偏好模型平滑打分 + 規則清單確定性校驗的雙軌獎勵、安全格式風格邏輯的底線門控一票否決、工具呼叫過程級獎勵、冗餘檢索階梯式降權)。預訓練即納入情感、語調、環境音等副語言特徵，話說半截、含糊、中途改口可結合上下文還原意圖。
  * **解決痛點 / 推薦場景**：**解決級聯式 (ASR → LLM → TTS) 在轉寫階段就丟掉語氣與停頓、以及端到端模型口語化後邏輯退化兩大痛點。** 模型能在對話中自行判斷是否聯網搜尋或呼叫工具，把「思考—呼叫—作答」收進同一條即時語音鏈路；另與騰訊音樂 TME 靈音 AI 團隊共同設計唱歌能力，可用歌手、專輯、曲風、語種、年份、熱度組合條件多輪點歌並直接演唱。已上線騰訊元寶 App 語音通話 (選「初語」音色) 與騰訊客服，適合即時客服、陪伴型語音助手這類既要低延遲又不能答錯的場景。
  * **量化基準 (騰訊官方說法，無獨立評測)**：官方未公布任何公開 benchmark 的具體分數，僅稱內部專家盲評顯著提升、公開語音交互 benchmark 綜合表現領先 (圖表未附數字與測試設定)；全篇唯一硬數字是上述 21% → 69% 的資料遷移保留率與 CT 的千萬小時級規模。低延遲設計：語音生成與文本生成採協同序列建模「邊想邊說」壓低首響延遲，並在第二階段大規模語音預訓練就注入文本正則化 (TN) 資料，讓數字、符號、縮寫不必等上下文完整才念得出來。
  * **資源**：[📱 元寶 App (語音通話選「初語」音色)](https://yuanbao.tencent.com/download) | [🌐 網頁版 Demo (騰訊雲 TRTC，單次最長 10 分鐘)](https://rtcube.cloud.tencent.com/component/hunyuan/index.html) | [📰 官方發布稿全文轉載 (語音之家)](https://www.speechhome.com/blogs/opensource/2121195493815095296)
  * **⚠️ 注意**：閉源產品模型：無參數規模、無模型卡、無權重開放，所有能力宣稱皆為官方自述、尚無第三方複現。騰訊雲 API 僅為「近期上線」的預告，無介面、配額與定價，勿寫成已開放。當前版本仍是輪流發言型態：全雙工插話、長期個性化記憶、前後台 Agent 協同是官方明列的下一步、尚未具備。

* **[Qwen-Audio-Agent](https://github.com/QwenAudio/qwen-audio-agent)** `[2026-07]` 🔥 `[全雙工語音Harness]` `[非阻塞多任務]` `[ACP協議生態]` `[擇時結果回流]` `[前台後台解耦]`
  * **核心優勢**：**打破「鍵盤等待」傳統互動，阿里巴巴 Qwen 團隊開源首個連接使用者與後台 Agent 的即時語音 Harness 系統！** 奠基於 Qwen-Audio-3.0-Realtime 全雙工模型與 Qwen-Audio-3.0 TTS 模型，首創「即時前台、Gateway 協調層、後台會話工作區」三層架構與單向依賴鐵律。系統支援全雙工連續對話與隨時語音打斷，並透過 `spawn_thinking` 達成非阻塞併發——派發後台任務時立即釋放控制權，多任務採每位 owner 獨立 FIFO 佇列串行匯入固定持久會話。結合嚴格的「擇時回流」機制（以播報完成為準、主動讓路當前對話、可續租 claim 防爭搶），僅暴露 8 項極簡前台工具，並支援 TUI、WebUI 與 macOS 桌面懸浮球多形態介面。
  * **解決痛點 / 推薦場景**：完美解決了傳統 Agent 協作中「使用者下達複雜指令後被任務阻塞、中途無法打斷或補充需求、以及多工具切換上下文斷裂」的致命痛點。 它不重複造輪子，而是透過標準 ACP stdio 協議化身「語音入口層」，無縫賦予現有 Agent 開口說話與即時協同的能力（原生支援 OpenCode、OpenClaw、Qoder、Kimi Code、Hermes、CodeBuddy 及 Codex 等）。極度適合**需一邊口述需求一邊即時查看進展的編程與研究工作流**、**打造具備高情商與深層執行力的 7×24 語音協作助理**，以及**為各類終端 Agent 快速賦能全雙工即時語音入口的開發團隊**。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/QwenAudio/qwen-audio-agent) | [📦 npm 套件頁](https://www.npmjs.com/package/qwen-audio-agent) | [📝 阿里語音 AI 架構詳解](http://mp.weixin.qq.com/s?__biz=MzA3MTQ0NTUyMw==&mid=2247489224&idx=1&sn=9c5ad0cef39f45a5cfc5175da883bb53)

* **[TEN Framework](https://github.com/TEN-framework)** `[2025-05-14]`
  * **核心優勢**：專為即時對話式 AI (Real-time Conversational AI) 打造的強大框架。
  * **解決痛點**：解決了 AI 語音助理最難的「什麼時候該講話」與「什麼時候該閉嘴」的問題。其內建的 **[ten-vad](https://zread.ai/TEN-framework/ten-vad)** (語音活動偵測) 與 **[ten-turn-detection](https://zread.ai/TEN-framework/ten-turn-detection)** (語音輪替偵測)，是實現自然打斷 (Interruption) 與流暢對話的核心組件。

* **[LiveKit Agents](https://github.com/livekit/agents)** `[持續更新]` 🔥 *(9.9k+ Stars)*
  * **核心優勢**：**基於 WebRTC 的頂規即時語音/視訊 AI Agent 框架！** 建構於 LiveKit SFU 伺服器之上，原生繼承 WebRTC 的抗弱網、自動重連與極低延遲特性。其最大亮點是內建基於 Transformer 的**「語義輪次檢測 (Semantic Turn Detection)」**與 ML 驅動的**「自適應打斷處理」**，能精準區分真實打斷與背景噪音（如咳嗽、嘆氣），在 500ms 重疊語音下實測精確率達 86%、召回率 100%。
  * **解決痛點 / 推薦場景**：**徹底解決傳統語音 Agent 依賴「固定靜音時長 (VAD)」導致的頻繁搶話與誤判問題。** 擁有極其豐富的生態，內建 64 個插件覆蓋所有主流 LLM、STT、TTS 與 Avatar。原生支援 MCP (Model Context Protocol) 協議與「多 Agent 狀態交接」。非常適合開發企業級全雙工語音客服、多模態視訊面試官、以及需要極低延遲的即時對話虛擬人。
  * **資源**：[🐙 GitHub](https://github.com/livekit/agents) | [🌐 LiveKit 官方網站](https://livekit.io/) | [📦 Plugins 官方目錄](https://github.com/livekit/agents/tree/main/livekit-plugins)
  <details>
  <summary><b>🛠️ 核心架構解析與開箱即用代碼 (點擊展開)</b></summary>

  #### ⚙️ 核心架構：Agent 如何入會
  Agent 以 WebRTC 參與者的身分直接加入房間 (Room)。工作流程分為四核心：
  1. **AgentServer (主進程)**：向 LiveKit 伺服器註冊，負責 Job 調度。
  2. **JobContext**：當使用者進入 Room，伺服器發起調度啟動 Job 子進程。
  3. **AgentSession**：管理 Agent 與終端使用者的互動容器，處理音視訊串流收發。
  4. **Agent**：帶有指令定義與工具 (Tools) 的 LLM 實體。

  #### 🎛️ 三種運行模式 (極度友善的開發體驗)
  支援免配伺服器的終端對話，也支援熱重載：
  * **Console 模式**：`python myagent.py console` (本地麥克風直接測試，免 Server)
  * **Dev 模式**：`python myagent.py dev` (熱重載 + 連接 LiveKit Server)
  * **Prod 模式**：`python myagent.py start` (生產環境優化部署)

  #### 🧩 強大生態與 MCP 支援
  透過 `pip install "livekit-agents[openai,silero,deepgram,cartesia,turn-detector]~=1.4"` 按需安裝。原生支援將 Python 函數轉為 LLM 工具，並可輕易串接 MCP 服務：
  ```python
  from livekit.agents import function_tool, RunContext

  @function_tool
  async def lookup_weather(context: RunContext, location: str) -> str:
      """查詢指定地點的天氣"""
      return f"{location} 的天氣是晴天，25°C"
  🚀 最小啟動範例 (Python)
  Python
  from livekit.agents import Agent, AgentSession, AgentServer, JobContext, RunContext, function_tool
  from livekit.plugins import openai, silero, deepgram, cartesia

  server = AgentServer()

  @server.rtc_session()
  async def entrypoint(ctx: JobContext):
    # 1. 定義 Agent 與工具
    agent = Agent(instructions="你是一個友善的語音助手", tools=[lookup_weather])
    
    # 2. 組合多模態管線 (簡寫語法亦可: stt="deepgram/nova-3")
    session = AgentSession(
        stt=deepgram.STT(),
        llm=openai.LLM(model="gpt-4.1-mini"),
        tts=cartesia.TTS(),
        vad=silero.VAD.load()
    )
    
    # 3. 啟動會話並加入 WebRTC 房間
    await session.start(agent=agent, room=ctx.room)
    await session.generate_reply(instructions="greet the user and ask about their day")
  </details>


* **[Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx)** `[持續更新]` 🔥
  * **核心優勢**：**端側語音神經網路高鐵！新一代 Kaldi (k2) 團隊打造的終極跨平台推論框架。** 提供 C++、Python、Go、Swift 等 12 種語言 API，並完美適配 iOS、Android、樹莓派、RISC-V 及國產 NPU（如瑞芯微、昇騰）。支援 ASR、TTS 與 VAD，無縫相容 Whisper、Zipformer 等主流模型。
  * **解決痛點 / 推薦場景**：**用工程極致換取部署下限，徹底解決「斷網/低算力」環境的語音 AI 落地難題。** 實現百毫秒級超低延遲流式推論。極度適合智能硬體/IoT（智慧音箱、掃地機器人、車機）、端側 App 離線開發，以及資料絕對不能上雲的隱私敏感場景（醫療病歷、金融會議）。
  * **資源**：[🐙 GitHub](https://github.com/k2-fsa/sherpa-onnx)

* **[Seeduplex](https://seed.bytedance.com/seeduplex)** `[閉源商業標竿]` 💎
  * **核心優勢**：**定義「邊聽邊說」的即時互動新高度，字節跳動首發原生全雙工語音大模型！** 已全量部署於「豆包 App」。徹底拋棄依賴 VAD 機械切音的半雙工架構，融合聲學與語義特徵。其具備強大的「聲學專注力」與「動態判停」機制，將打斷響應延遲大幅縮短 300ms，誤回覆率與搶話比例驟降近一半。
  * **解決痛點 / 推薦場景**：**完美解決傳統語音助理「頻繁搶話」、「無法過濾背景噪音」與「不允許思考留白」的三大死穴。** 無論是在吵雜的咖啡廳閒聊、車內導航播報中下達指令，或是英文面試時因卡頓而產生停頓，Seeduplex 都能像真人一樣耐心等待或即刻響應。這是產業界開發高階語音 Agent、即時虛擬陪伴時，必須親自體驗的效能天花板。
  * **資源**：[🌐 官方專案主頁](https://seed.bytedance.com/seeduplex) | 📱 **體驗方式**：下載最新版豆包 App 使用「打電話」功能

  <details>
  <summary><b>📊 核心突破與真實場景實測數據 (點擊展開)</b></summary>

  #### 🛡️ 精準抗干擾 (聲學專注力)
  * **數據表現**：誤回覆率、誤打斷率較半雙工模型**降低 50%**。
  * **實測場景**：在多人重疊對話中，能精準辨識指向自己的指令；能聯動環境音（如背景正在播放景點介紹），結合對話上下文給出貼合的回應，不再被無關人聲輕易觸發。

  #### ⏱️ 動態判停 (快慢有度，收放自如)
  * **數據表現**：搶話比例下降 40%；判停延遲降低約 250ms。整體通話滿意度絕對值提升 8.34%。
  * **實測場景**：
    * **思考留白**：當用戶說話中途卡頓（如構思外語詞彙），模型能感知語義未完成，耐心等待而不誤判結束。
    * **快問快答**：在飛花令等高節奏遊戲中，話音剛落即刻無縫響應。
    * **瞬間打斷**：當用戶說出「等一下」，模型能瞬間停播收聲，無縫轉入聆聽狀態。
  </details>

---

### 🔮 產業洞察與未來趨勢 (Industry Trends)
* **[小米語音首席科學家 Daniel Povey：語音辨識捲完了，下一個機會在哪裡？](https://www.jiqizhixin.com/articles/2025-01-19-4?)** `[2025-01-19]`
  * **推薦理由**：Kaldi 之父 Daniel Povey 的深度觀點。當標準語音辨識的準確率已經逼近人類極限，未來的語音戰場將轉向「語音到語音 (Speech-to-Speech) 的端對端大模型」以及更深層的語意與情緒理解。

---

### 📚 語音底層基礎知識 (Fundamentals)
無論是想自己訓練模型，還是理解音訊底層邏輯，這些資源能幫你打穩基本功：

#### 影音底層原理與技術綜述
* **[音視頻開發基礎入門](https://zhuanlan.zhihu.com/p/577850804)**：徹底搞懂聲音採集、採樣率 (Sample Rate)、量化位元數與碼率等底層物理聲學知識。
* **[萬字語音合成基礎與論文總結](https://mp.weixin.qq.com/s/S9T9fk9THUF3JQRnNuOM7Q)**：從傳統拼接合成到深度學習端對端 TTS 的完整技術脈絡梳理。

---

## Speech-Recognition
**中文語音辨識 (Chinese Speech Recognition)**

> **免切片端到端模型大幅降低了長語音轉寫的運算成本。** 實測改進版 Faster-Whisper 模型，在不損失字錯率 (WER < 5%) 的前提下，可將 1 小時音檔的處理時間從 10 分鐘縮短至 30 秒，並節省 70% 的 VRAM 消耗。

> [🌐 更多 ASR 資源](https://twman.org/AI/ASR/index.html)

-----

**ASR 選型結論 (先講答案)**

* **中文、中英混雜、方言場景**：先看亞洲中文特化陣營 (SenseVoice、FunASR 生態)，中文語境與速度通常比 Whisper 系更合手。
* **多語、字幕時間戳、長音檔轉寫**：先看 Whisper 生態 (Faster-Whisper、WhisperX)，工具鏈最完整，部署參數見本文「實作速查」一節。
* **即時串流 (字幕、語音客服)**：選原生支援串流的架構，不要拿批次模型硬改，延遲量級完全不同。
* **不想自己部署**：直接看本頁開頭的「語音識別 / 合成平台價格比較」，用雲端 API 換時間。

### 👑 2026 全球開源 ASR 語音辨識模型大比拚 (非中/歐美大廠篇)

在語音辨識領域，目前主要分為兩大陣營：一派是歐美主導的 **「Whisper 生態系與巨頭大模型」**，專注於極限吞吐量與串流延遲；另一派則是亞洲大廠針對 **「中文語境、方言與複雜環境」** 特化的 SOTA 模型。

#### 1. 歐美 AI 巨頭與 Whisper 生態系 (效能與極速)
*解決痛點：極致壓榨推理速度、精準時間戳對齊，以及串流即時辨識。*

| 模型/工具名稱 | 開發團隊/生態 | 💡 核心優勢與解決痛點 | 🚀 推薦適用場景 & 規格標籤 |
| :--- | :--- | :--- | :--- |
| **Sherpa-onnx** | 🌐 **k2-fsa 團隊** | **全能型本地端語音部署神器**。基於 ONNX Runtime，解決了移動端需自行編寫大量 JNI 程式碼的痛點，單一 AAR 即可支援流式 ASR、VAD 與 TTS。 | 離線語音助理、Android/iOS 原生開發<br>`[本地部署]` `[流式識別]` |
| **WhisperX** | 開源社群 | **精準時間戳**：強力對齊字級時間戳，解決原版糊在一起的問題。 | 會議紀錄、自動上字幕 |
| **Distil-Whisper** | 開源社群 | **輕量極速**：模型縮小 49%，速度提升 6 倍，保留 99% 精準度。 | 本地伺服器、英文場景 |
| **Insanely-Fast-Whisper** | 開源社群 | **天下武功唯快不破**：底層優化，推理速度達到令人髮指的地步。 | 海量音檔批次處理 |
| **CarelessWhisper** | 開源社群 | **低延遲串流**：微調 Whisper 實現接近非串流式的精準度。 | 語音助理、直播字幕 |
| **Parakeet-tdt-0.6b-v3** | **NVIDIA** | **吞吐量王者**：1秒轉錄1小時音訊！輝達最強開源模型之一。 | 企業級資料清洗 |
| **Voxtral (Mini 4B)** | **Mistral AI** | **實時對話**：超越 GPT-4o mini 的語音能力，歐洲巨頭首發。 | 整合 LLM 的語音應用 |
| **OpusLM** | **CMU** | **多模態統一**：學術界重磅！統一語音辨識、合成與文字理解。 | AI 研究、多模態系統 |
| **MedASR** | **Google** | **醫療專精**：解決醫學專業術語難以辨識的痛點。 | 醫療院所、數位健康 |
| **[MAI-Transcribe-1](https://microsoft.ai/news/today-were-announcing-3-new-world-class-mai-models-available-in-foundry/)** `[2026-04]` 🔥 | **Microsoft AI** | **25 種語言性能全數超越 Whisper-large-v3**。解決了長音訊轉寫「越播越崩」的語意偏差，批量轉寫速度提升 2.5 倍，且價格僅每小時 0.36 美元，徹底瓦解高昂轉錄成本。 | 全球化會議逐字稿、多人 Podcast 轉錄、多語言客服系統<br>`[性價比之王]` `[超越Whisper]` |
| **[MAI-Voice-1](https://microsoft.ai/news/today-were-announcing-3-new-world-class-mai-models-available-in-foundry/)** `[2026-04]` | **Microsoft AI** | **1 秒生成 60 秒極致自然語音**。針對長時間敘事優化，完美保留音色一致性與豐富情感，並支援「秒級」小樣本語音克隆。 | 互動式虛擬助理、長篇有聲書製作、遊戲 NPC 語音<br>`[超低延遲]` `[高保真克隆]` |

* **[parakeet.cpp (NVIDIA Parakeet C++ 實作)](https://github.com/mudler/parakeet.cpp)** `[2026-06]` 🔥 `[C++17重寫]` `[極速ASR]` `[邊緣運算]` `[流式識別]` `[ggml架構]`
  * **核心優勢**：**打破 NVIDIA NeMo 笨重的 PyTorch 依賴，以純 C++ 與 ggml 架構達成「零精度損失」的極速 ASR 推理！** 完美移植 NVIDIA 頂級的 Parakeet 語音家族（含最新支援 40+ 語言的 Nemotron-3.5-ASR 流式模型）。在 CPU 環境下，推理速度不但達官方 NeMo 的 2.5 倍，更比 Whisper large-v3-turbo 狂飆快 27 倍（GPU 亦快 12 倍），且字錯率 (WER) 保持驚人的 0% 完全對齊。原生內建 OpenAI 相容 API 與精準字級時間戳。
  * **解決痛點 / 推薦場景**：**完美解決傳統語音大模型「吃記憶體、部署包龐大、CPU 推理慢如牛」的致命痛點，是取代 Whisper 進行輕量化部署的新霸主。** 經過 q8_0 量化後的 0.6B 模型僅約 500MB，極度適合資源受限的**端側/邊緣運算設備 (Edge AI)**、需要極低延遲的**高併發即時字幕與語音助理**，以及想無痛將語音辨識功能直接嵌入現有應用程式的企業級 C++ 開發團隊。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/mudler/parakeet.cpp) | [🤗 GGUF 模型權重](https://huggingface.co/mudler/parakeet-cpp-gguf)

* **Microsoft Foundry-Local Edge ASR (Nemotron-0.6B)** `[2026-04]` 🔥
  * **核心優勢**：**打破流式識別準確率崩盤魔咒！670MB 體積極致壓縮，純 CPU 實現 6 倍即時超高速推理。** 微軟最新釋出的端側語音黑科技，基於 NVIDIA Nemotron-0.6B 的「快取感知 (cache-aware)」架構進行深度改造。它採用創新的 **int4-k-quant 混合精度量化**（依據權重重要性保留注意力機制的高精度，並大幅壓縮中間層），將模型體積暴砍 73% 的同時，詞錯率 (WER) 僅微幅退化 0.17 個百分點 (8.20%)。徹底解決了多數開源模型（如 Qwen3-ASR）在切換為流式切片處理時，因前後文斷裂導致錯誤率翻倍的致命缺陷。
  * **解決痛點 / 推薦場景**：**完美解決了傳統高精度 ASR（如 Whisper Large）「極度吃顯存、會卡頓」與雲端 API「延遲高、隱私外洩風險」的兩難痛點。** 演算法延遲低至無感的 0.56 秒，讓低階筆記型電腦或記憶體受限的邊緣設備 (Edge Devices) 也能流暢運行商用級別的即時語音識別。是打造**完全離線的隱私語音助手**、**本地高併發會議即時字幕**、以及**無網環境穿戴式裝置 (Wearables)** 的工業級端側首選。

---

#### 2. 亞洲頂尖開源 ASR 模型 (中文語境特化篇)
*如果你處理的音訊包含大量複雜的中文方言、中英夾雜，或是極具挑戰性的長時段錄音，以下模型目前處於領先地位。（註：注重地緣資安合規的專案，請自行評估導入風險）*

| 模型名稱 | 開發團隊 | 💡 核心優勢與突破點 | 🚀 推薦場景 |
| :--- | :--- | :--- | :--- |
| **FireRedASR2S** | 🇨🇳 **小紅書** | **SOTA 工業全能系統**：在複雜口音與噪音場景下辨識率極強悍。 | 短影音、內容監控 |
| **Qwen3-ASR** | 🇨🇳 **阿里巴巴** | **多語種霸主**：吊打原生 Whisper，支援高達 52 種語言和方言。 | 出海企業、多語客服 |
| **VibeVoice-ASR** | 🇨🇳 **微軟亞洲** | **拒絕切片**：64K 超長窗口，一次吞下 60 分鐘音訊並吐出結構化結果。 | 長篇演講、一小時會議 |
| **Fun-ASR** | 🇨🇳 **阿里達摩院** | **小參數大能量**：0.8B 效能直逼 12B，支援離線轉寫 SDK。 | 邊緣運算、本地部署 |

---

### 🔥 2025-2026 最新 ASR 模型資源庫 (完整收錄)

#### 🇨🇳 亞洲與中文特化模型 (Chinese & Asian Languages)

<a id="upd-hy-asr-3"></a>
* **[騰訊混元 Hy ASR 3.0 (九大方言區辨識加上下文同音詞消歧，已上線元寶與騰訊雲多項產品)](https://arxiv.org/abs/2611.14908)** `[2026-12-14]` `[語音辨識]` `[ASR]` `[方言辨識]` `[上下文消歧]` `[熱詞增強]`
  * **核心優勢**：**Hy ASR 3.0 以 Hy3 大型語言模型為底，採音訊編碼器、音訊轉接器與語言模型解碼器協同架構，12 月 14 日已上線元寶、騰訊雲語音辨識與 TRTC、WorkBuddy、ima、騰訊音樂與騰訊客服。**支援官話、粵語、閩語、吳語、客家話、湘語、晉語、贛語與徽語九大方言區，並以上下文處理同音詞，另有分級熱詞增強。
  * **解決痛點 / 推薦場景**：**解決了「標準國語辨識準，方言、老人小孩、低音量與吵雜環境就掉字」的痛點。**舊方法：聲學模型只聽聲音，專有名詞與同音詞靠事後修正。甜點區：中文客服逐字稿、會議與訪談轉錄、方言內容檢索；熱詞分級適合先保住人名與產品名不漏辨識的場景。
  * **量化基準 (騰訊官方公布，尚未獨立複現)**：24 個公開測試集的彙總錯誤率，官話 4.64%、英文 5.22%、粵語 5.06%，官方稱三者與方言皆為受評模型最低。內部測試中，1 至 10 分鐘長音訊字元錯誤率 2.35%，老人與兒童語音 6.25%，低音量與吵雜音訊 7.49%；句內上下文關鍵詞召回 61.88%，歷史問答上下文 83.94%。
  * **資源**：[技術報告 (arXiv:2611.14908)](https://arxiv.org/abs/2611.14908)
  * **查證狀態**：技術報告於 11 月 11 日投稿，12 月 14 日為產品正式發布與上線；彙總錯誤率與內部測試皆為騰訊公布，尚未獨立複現。未見公開權重與授權資訊，目前以騰訊產品與雲端服務形式提供；熱詞分級選擇仍在灰度推出，尚未全量。

* **[Xiaomi-CocktailASR-1](https://github.com/xiaomi-research/xiaomi-cocktailasr-1)** `[2026-09]` 🔥 `[目標說話人ASR]` `[雞尾酒會效應]` `[端到端]` `[負樣本拒識]` `[CoT推理]`
* **核心優勢**：**參考語音即聲紋提示：免語音分離、端到端定向轉寫多人混合語音！** 0.6B 音訊編碼器＋線性 Adapter＋Qwen3-8B；輸入為「參考語音＋1 秒靜音＋待識別混合音訊」，參考語音直接作為目標說話人的條件提示，模型在混合音訊中尋找對應聲紋並轉寫。LibriMix 2mix WER 4.11%、LibriSpeechMix 2mix 2.90%、真實會議 AliMeeting-Far 20.63%（前 SOTA 27.5%）、AMI-SDM 21.81%，多項達 SOTA；單人場景 LibriSpeech 1.73%、AMI-IHM 8.89%、CommonVoice 中文 4.95%，與主流 ASR 相當。
* **解決痛點 / 推薦場景**：**終結「分離→辨識」多級管線的誤差級聯。** 傳統 TS-ASR 需經 VAD、語音分離、說話人識別、ASR 多個環節，前級分離品質直接拖累後級轉寫；CocktailASR-1 以單一端到端模型完成，並以負樣本訓練學會「目標缺席時輸出空文本」（LibriSpeech 拒識率 79.59%、Aishell 75.35%，正樣本誤拒僅 0.36%），CoT 模式還可輸出說話人數、性別、聲紋相似度等中間推理（LibriMix 2mix 從 4.11% 降至 3.87%）。極度適合**多人會議定向轉寫**、**語音助手多講者抗干擾**、**車載／家庭多聲源語音控制**、**客服通話單方轉寫**。
* **資源**：[🐙 GitHub 官方倉庫](https://github.com/xiaomi-research/xiaomi-cocktailasr-1) | [📄 論文](https://arxiv.org/abs/2609.11274) | [🤗 Hugging Face](https://huggingface.co/Ease3/Xiaomi-CocktailASR-1)


* **[Mega-ASR](https://github.com/xzf-thu/Mega-ASR)** `[2026-05]` 🔥
  * **核心優勢**：**打破實驗室 1% 錯誤率的虛假繁榮，專為真實世界「複合聲學退化 (in-the-wild²)」打造的抗噪語音辨識霸主！** 面對遠場、混響、電子失真與傳輸丟包等多重疊加的嚴苛環境，Mega-ASR 透過 200 萬筆精準校準的野外合成數據進行訓練。它首創 A2S-SFT 漸進式訓練（先專注抓取聲學證據，再放開 LLM 語意先驗），並結合 DG-WGPO 雙粒度強化學習機制，動態達成「聽不清時先救句子骨架，聽得清再精修詞彙細節」。搭配內建的輕量化 Router 路由機制，在大幅提升抗噪能力的同時，完美保全了乾淨音訊的極高辨識率。
  * **解決痛點 / 推薦場景**：**完美解決傳統 ASR 模型離開錄音室後，在車站、工地或嘈雜會議室中容易大段漏聽、產生嚴重語意幻覺的致命痛點。** 極度適合企業部署於**戶外物聯網 (IoT) 語音聲控**、**高噪音車載 Voice Agent**、以及**真實複雜場景的多人會議轉寫系統**。這是讓 AI 語音助理真正走出實驗室、落地物理世界的工業級首選。<br>`[抗噪ASR]` `[複合聲學退化]` `[消除語意幻覺]` `[真實世界部署]`
  * **資源**：[🐙 GitHub](https://github.com/xzf-thu/Mega-ASR) | [📄 論文](https://arxiv.org/abs/2605.19833) | [🌐 專案主頁](https://xzf-thu.github.io/Mega-ASR/)

* **[StepAudio 2.5 ASR](https://platform.stepfun.com/docs/zh/guides/models/stepaudio-2.5-asr)** `[2026-04-24]` 🔥
  * **核心優勢**：**導入 LLM MTP 並行預測技術的 ASR 效率革命，推理速度暴增 400%！** 階躍星辰 (StepFun) 發布的新一代語音大模型，採用 Audio Encoder + LLM + MTP-5 深度融合架構。它從底層打破了傳統 ASR 自回歸逐字生成的效率瓶頸，實時比 (RTF) 低至驚人的 0.0053（轉寫 1 小時音訊僅需約 19 秒），且 API 呼叫成本狂降 80% (僅約 0.15 RMB/小時)，展現出破壞性的極致性價比。
  * **解決痛點 / 推薦場景**：**徹底解決長音檔「切片導致語意斷裂」與「商業大批量轉寫成本過高」的雙重痛點。** 復用大語言模型原生的 32K 上下文視窗，完美支援高達 30 分鐘連續音檔「一刀未剪」的端到端完整轉寫，解決了長文本識別常見的精度逐級衰減問題。極度適合用於**海量會議紀錄歸檔**、**長篇 Podcast/採訪逐字稿**、**企業客服錄音大數據質檢**，以及需要精準還原口語特徵與中英夾雜的複雜語境。（⚠️ **實戰避坑指南**：實測發現在「上傳音檔模式」處理非標準或特定音源時，偶有辨識不到清晰語音的穩定性波動，建議企業在正式上線前針對私有場景進行灰度測試）。
  * **資源**：[🌐 線上體驗中心](https://www.stepfun.com/studio/audio?tab=speech-recognition) | [📖 API 整合文件](https://platform.stepfun.com/docs/zh/step-plan/integrations/audio-api) | [📊 Model Card](https://stepaudiollm.github.io/step-audio-2.5-asr/model-card/)

* **[FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)** `[2026-02-12]` 🔥
  * **核心優勢**：**小紅書開源的工業級「四合一」全能語音系統，SOTA 級的方言與歌聲辨識霸主。** 首創將 VAD (語音活動檢測)、LID (語種路由)、ASR (語音辨識) 與 Punc (標點預測) 完美整合的端到端管線，徹底消除傳統模組拼湊導致的前後級「誤差級聯」問題。
  * **解決痛點 / 推薦場景**：**直擊工業界「長音頻漏切」、「方言/中英夾雜」與「背景噪音干擾」三大痛點。** 憑藉近 20 萬小時高質量數據，精準拿捏 100+ 語言與 20+ 中國方言（粵/吳/閩/藏語等），甚至連高難度的「唱歌歌詞」都能極致還原。極度適合高併發的短影音自動字幕、Podcast 長音頻逐字稿、以及複雜環境下的客服質檢系統。
  * **模組亮點**：
    * **FireRedVAD**：僅 0.6M 參數 (~2.2MB)，改用人工標註聲學庫，抗噪極強，F1 分數 (97.57%) 完勝 Silero 與 WebRTC。
    * **FireRedASR2**：提供 LLM 版 (8B+) 與 AED 版 (1B+)。AED 版新增後置 CTC 分支，兼顧高精度與「詞級時間戳」。
    * **FireRedLID & Punc**：層級標籤精準路由語種，標點預測模型經 185 億漢字微調，大幅提升文本閱讀性。
  * **資源**：[🐙 GitHub](https://github.com/FireRedTeam/FireRedASR2S) | [🤗 Hugging Face](https://huggingface.co/FireRedTeam) | [🌐 線上 Demo](https://huggingface.co/spaces/FireRedTeam/FireRedASR)

  <details>
    <summary><b>📊 核心實測對標數據 & 💻 本地部署指南 (點擊展開)</b></summary>
    
    #### 🏆 ASR 綜合表現 (字錯誤率 CER%，越低越好)
    | 測試集類別 | FireRedASR2-LLM | FireRedASR2-AED | Doubao-ASR | Qwen3-ASR | Fun-ASR |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | **4個普通話集 (平均)** | **2.89** | 3.05 | 3.69 | 3.76 | 4.16 |
    | **19個方言集 (平均)** | **11.55** | 11.67 | 15.39 | 11.85 | 12.76 |
    | **唱歌歌詞 (opencpop)** | **1.12** | 1.17 | 4.36 | 2.57 | 3.05 |

    #### 🛡️ VAD 效能對比 (FLEURS-VAD-102 多語言集)
    | 指標 | FireRedVAD | Silero-VAD | TEN-VAD | FunASR-VAD | WebRTC-VAD |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | **F1 Score (%) ↑** | **97.57** | 95.95 | 95.19 | 90.91 | 52.30 |
    | **誤報率 FAR (%) ↓** | **2.69** | 9.41 | 15.47 | 44.03 | 2.83 |
    | **漏報率 MR (%) ↓** | 3.62 | 3.95 | 2.95 | **0.42** | 64.15 |
    *(註：FireRedLID 準確率 97.18% 亦優於 Whisper 的 79.41%；標點預測 FireRedPunc F1 達 78.90%，遠超 FunASR-Punc)*

    #### 🚀 企業級部署與加速指南
    * **硬體與音頻規範**：必須為 `16kHz`, `16-bit`, 單聲道 PCM WAV。AED 版建議音頻 `≤60秒`，LLM 版建議 `≤40秒`。
    * **極速推理支援**：原生支援 **vLLM**，且 AED 版獲 NVIDIA 貢獻 **TensorRT-LLM** 加速，單卡 H20 推理比 PyTorch 快 **12.7倍**。

    **💻 Python 開箱即用 API：**
    ```python
    from fireredasr2s import FireRedAsr2System, FireRedAsr2SystemConfig

    # 默認配置自動串聯 VAD → LID → ASR → Punc 四大模組
    config = FireRedAsr2SystemConfig()  
    asr_system = FireRedAsr2System(config)

    # 輸出結構化 JSON：含標點文本、毫秒級時間戳、語種、置信度、詞級切分
    result = asr_system.process("assets/hello_zh.wav")
    print(result)
    ```

</details>


- **[Qwen3-ASR + vLLM 高併發部署](https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B)** `[2026-04]` 🔥 *(取代原本 2026-01-30 的舊版目)*
  - **核心優勢**：**高併發直接拉滿的工業級語音辨識神作**。將開源頂規的 Qwen3-ASR (支援 52 種語言及閩南語、粵語等複雜中文方言) 結合 vLLM 推理引擎，實現極低延遲（20 字音訊僅需 ~300ms）與超高吞吐量，徹底解放 GPU 算力。
  - **解決痛點 / 推薦場景**：完美解決傳統開源模型面對大量並發請求時容易卡死或延遲過高的痛點。官方提供標準化 Docker 映像檔 (`qwenllm/qwen3-asr`)，大幅降低環境配置門檻，是打造**高併發自動上字幕**、**企業級多語種客服**的絕對首選。
  - **資源**：[🤖 ModelScope 下載](https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B) | [📦 Docker 映像檔](https://hub.docker.com/r/qwenllm/qwen3-asr) | [📝 vLLM 部署指南參考](https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B/summary)
  <br>`[高併發首選]` `[極低延遲]` `[中文方言霸主]`

- **2026-01-30 Qwen3-ASR**
  - **說明**：支援52 種語言和方言，吊打 Whisper。
  - **資源**：[🤗 HuggingFace DEMO](https://huggingface.co/spaces/Qwen/Qwen3-ASR) | [📝 公眾號解讀](https://mp.weixin.qq.com/s/-7gm2BstDVxTkJ6lD3Znmg)

- **2025-12-16 Fun-ASR**
  - **說明**：主打極致性價比與輕量化，僅需極低顯存即可在本地端流暢運行 0.8B 模型。內建完善的離線轉寫 SDK，適合邊緣運算設備或封閉內網環境部署。
  - **資源**：[🐙 GitHub](https://github.com/FunAudioLLM/Fun-ASR) | [📝 中文解讀](https://zhuanlan.zhihu.com/p/1984310683358217029) | [📝 微信微調教學](https://mp.weixin.qq.com/s/M1vGqFZV5MWREkSyx2-ITw)

- **2025-12-15 GLM-ASR**
  - **說明**：解決複雜聲學環境、方言辨識以及低音量語音。
  - **資源**：[🐙 GitHub](https://github.com/zai-org/GLM-ASR) | [🤗 HuggingFace](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) | [📝 中文解讀](https://zhuanlan.zhihu.com/p/1983951645055419349)

- **[2025-04-02] Dolphin**
  - **說明**：Large-Scale ASR Model for Eastern Languages。
  - **資源**：[🐙 GitHub](https://github.com/DataoceanAI/Dolphin) | [📄 arXiv](https://arxiv.org/abs/2503.20212)

* **[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)** `[持續更新]` 🔥
  * **核心優勢**：**Whisper 的最強本地端平替，ASR + 情感識別 + 音訊事件檢測「三合一」大模型！** 阿里通義實驗室推出的開源神作。推理速度比 Whisper-Large 快高達 15 倍（10 秒音訊僅需 70ms），支援 50+ 語言。不僅能精準轉錄文字，還能同步辨識說話者的情緒（開心、緊張等）與環境背景音（掌聲、音樂等）。
  * **解決痛點 / 推薦場景**：**徹底解決本地端語音模型「太慢」、「太吃硬體」以及「缺乏語境感知」的三大痛點。** 硬體門檻極低，Small 模型僅需 8GB 記憶體，純 CPU 也能流暢運行。極度適合開發完全離線的隱私語音輸入法（如 Mac 上的 Murmur）、低成本長照輔助設備，或是需要感知用戶情緒的虛擬 AI 伴侶。
  * **資源**：[🐙 GitHub](https://github.com/FunAudioLLM/SenseVoice) | [🌐 專案主頁](https://funaudiollm.github.io/) | [📝 深度解讀與實測](https://mp.weixin.qq.com/s/_bfFhuG8h_sPQ8L_MEKTJw)
  - **[2024-07-03] SenseVoice**
    - **說明**：阿里開源，支援偵測掌聲、笑聲等非語音事件。
    - **資源**：[🌐 Project](https://funaudiollm.github.io/) | [📝 中文解讀](https://mp.weixin.qq.com/s/q-DyyAQikz8nSNm6qMwZKQ)

  <details>
  <summary><b>💻 30 秒快速上手程式碼 & 真實落地案例 (點擊展開)</b></summary>

  #### 🏆 輕量化真實落地案例
  * **Murmur**：完全離線的 macOS 免費語音輸入法，採用 Native Swift 呼叫 SenseVoice ASR。
  * **Voily**：結合 MLX 框架在 Apple Silicon 本地端運行的 AI 語音輸入法，實現極低延遲的流式輸出。
  * **極低成本終端方案**：開發者實測使用「8GB 二手手機 + SenseVoice + Qwen 0.6B」，成本甚至低於樹莓派，即可打造強大的邊緣語音 AI 設備。

  #### 🚀 Python 開箱即用 API (純 CPU 可跑)
  無需複雜配置，一行指令安裝 `pip install funaudio`，即可同時輸出文字與情感標籤：

  ```python
  from funaudio import SenseVoiceSmall

  model = SenseVoiceSmall()
  audio_path = "your_audio.wav"
  result = model.transcribe(audio_path)

  print(f"📝 轉錄文本: {result['text']}")
  print(f"🎭 情感標籤: {result.get('emotion', 'N/A')}")

(註：命令列模式亦支援直接輸出 JSON 格式：funaudio --model sensevoice-small --file test.wav --output-format json)

  </details>

---

#### 🌐 國際巨頭與創新架構 (Global Tech & Innovations)

* **[Cohere Transcribe 2 / Nano（Cohere：Apache 2.0 開源，14 語轉錄＋時間戳＋去口頭詞模式）](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** `[2026-12-07]` 🔥 `[開源權重]` `[ASR]` `[時間戳]` `[Apache 2.0]` `[輕量部署]`
  * **核心優勢**：**2B 旗艦與 450M 輕量版同一架構，英文錯誤率直逼閉源水準，輕量版筆電就能跑。** Cohere 2026-12-07 以 Apache 2.0 開源 Transcribe 2（2B）與 Nano（450M），支援含中文在內的 14 種語言，新增詞級時間戳（10ms）與去除口頭詞的 clean 模式，另有保留原話的 verbatim 模式；自動語言偵測、靜音誤觸大幅改善（HushBench：2B 0.00%、Nano 0.61%，前代 48.71%）。英文 Open ASR Leaderboard 7 個公開集：2B 4.39%、Nano 5.22%；FLEURS 14 語平均錯誤率 2B 2.99%、Nano 4.51%（前代 5.33%）。單張 H100 跑 vLLM 長音檔線上服務，吞吐 2B 4,310 倍、Nano 8,120 倍即時。
  * **解決痛點 / 推薦場景**：**開源轉錄要不是太重、就是缺時間戳與清理模式，下游做字幕與會議紀要還要再洗一遍。** 2B 與 Nano 把時間戳、去口頭詞、自動語言偵測一次給齊，Nano 450M 參數在本機與邊緣裝置都跑得動，OpenRouter 每小時約 0.09／0.03 美元，試用 API 就能先驗證。極度適合**預算有限的輕量上線**、**字幕製作**、**短音檔批次轉寫**；中英夾雜頻繁的場景選 2B，不要選 Nano。
  * **資源**：[🤗 HF 模型卡 Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [🤗 HF 模型卡 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | [📝 獨立實測 Typd（14 語對照）](https://gettypd.app/benchmarks/) | [📝 台灣實測：同一段台灣音檔對打 WhisperX（Medium）](https://medium.com/@lawrens.pai/cohere-transcribe-2-vs-whisperx-same-taiwanese-audio-one-less-tool-7067d5578c2f)
  * **查證狀態**：繁體中文重點：沒有任何針對繁體中文的公開評測，所有中文測試都用簡體參考文本（FLEURS cmn_hans_cn、AISHELL-1）；台灣實測（Lawrence Bai，2026-12，同一段台灣音檔對打 WhisperX）顯示 Cohere 預設輸出簡體，14 語沒有繁體選項，要繁體須接 OpenCC 後處理，專有名詞仍要人工校對。中文數字：FLEURS CER 2B 6.84%／Nano 8.83%（官方；Whisper large-v3-turbo 7.96%）；獨立實測 Typd 6.7%／7.7%；Nano AISHELL-1 CER 8.14%。中英夾雜 SwitchLingua：2B 7.05%，Nano 14.91%，差兩倍。Nemotron 對照：朗讀 CER 約 8.62%，但多講者中文會議 AliMeeting 34.95% cpCER。限制：試用 API 每分鐘 20 次、每月 1,000 次請求、單檔上限 25MB；本機部署需 Python 3.11+、Transformers 5.27.0，超過 35 秒自動分塊；模型本身不支援講者分離、原生串流、自訂詞彙表與翻譯，完整工作流須另行拼裝。

* **[Nemotron 3.5 Transcribe（NVIDIA：40 語轉錄＋說話人標註＋翻譯＋錄音問答，單一檢查點）](https://huggingface.co/blog/nvidia/nemotron-transcribe-granary)** `[2026-10-28]` 🔥 `[多語ASR]` `[說話人標註]` `[錄音問答]` `[MoE]` `[Granary-v2]` `[OpenMDW]`
  * **核心優勢**：**錄音轉寫不必再串四個模型：轉錄、說話人標註、翻譯、錄音問答全部收進同一個可用自然語言指令操控的檢查點，而且單張 GPU 就跑得動。** 30B 參數的混合專家架構（語音編碼器＋混合 Mamba-Transformer 語言模型），每 token 僅啟用約 4B 參數；轉錄 40 語、31 語與英文互譯、13 語說話人標註，單檔最長 1 小時、最多標註 8 位說話人，支援詞級時間戳。同一段錄音換一句指令就換一種輸出：逐字稿、清理版、翻譯、會議決策問答皆可；還能先給術語表與格式慣例，讓醫療、金融、法律專有名詞一次拼對。部署支援 vLLM 與 SGLang-Omni，BF16／FP8／NVFP4 權重已上 HF 與 ModelScope，NeMo-Speech.cpp 本地版與量化版隨後到。
  * **解決痛點 / 推薦場景**：**解決了「會議錄音要先轉寫、再跑說話人分離、再翻譯、再摘要，四段管線四處掉字、說話人對不上、術語拼錯」的痛點。** 舊方法：ASR、diarization、翻譯、摘要各一模型，串接誤差層層放大，重疊對話與插話最容易掉字；閉源語音 API 則有敏感錄音外流與長期成本問題。甜點區：企業會議與客服錄音的本地轉寫歸檔、醫療問診與法務訪談的術語敏感逐字稿、跨國團隊的多語會議紀錄；搭配同日釋出的 Granary v2（46 萬 3062 小時、48 語、16 語料來源的公開資料清單與可重用清洗管線，三種轉寫格式）與 NeMo Speech 微調流程，可把模型調成自家口音與術語。極度適合**錄音涉密、不想上雲，又要多語與說話人標註一次到位的團隊**。
  * **量化基準（NVIDIA 官方公布，含第三方榜單引用）**：HF Open ASR Leaderboard 英文軌：開源模型第一，平均詞錯率 5.33%（API 模型排除在該排名外）；多語軌 7 語平均 4.62%、長格式軌 10.98%，皆為模型卡對照組中最低。Artificial Analysis 語音轉文字榜：AA-WER 2.8%，與 Mistral Voxtral Small 並列開源第一，但 active 參數僅約其六分之一（4B 對 24B）；AA-AgentTalk 保留集 1.8%（次佳開源 2.3%）。說話人標註：David AI DAI-ASR-I18N 21 語 diarization 軌錯誤率 18.26%，14 個系統中最低，微勝自家專用 Nemotron 3 Diarization 的 18.38%；VoiceArena Diarization-Bench 英文全場景 14 系統第一，cpWER 32.4%，漏字率僅 8.32%（中位數約 31%）。吞吐：官方稱單張 RTX PRO 6000 Blackwell Server Edition、NVFP4 精度、30 秒短檔高併發下，100 小時音訊不到 3 分鐘跑完。領域適應實證：Eka Care 印度醫療語音基準，僅改提示詞 WER 從 30.8% 降至 23.8%，微調後全集 11.8%；保留說話人切分的乾淨測試上，微調把最佳提示詞基線的 22.44% 壓到 12.17%（相對降 45.8%），約 14 GPU 小時（單張 GB300），代價是通用英文 LibriSpeech test-clean 從 1.54% 微升至 1.69%。
  * **資源**：[🤗 NVIDIA 官方發布（Hugging Face 部落格）](https://huggingface.co/blog/nvidia/nemotron-transcribe-granary) | [🤗 HF 模型卡](https://huggingface.co/nvidia/Nemotron-3.5-Transcribe) | [📰 發布報導（TechCrunch，2026-10-28）](https://techcrunch.com/2026/10/28/voice-ai-in-vogue-nvidia-releases-new-open-transcription-model/)
  * **查證狀態**：關鍵限制誠實列出：只處理錄好的音檔，不支援即時串流，要即時字幕請用同家族的流式版或其他串流模型；音訊問答僅英文受訓；各任務的語言支援度不同，選型前務必查模型卡的任務×語言矩陣。數字出入提醒：總參數次級報導有 30B 與 34B 兩種說法，以官方部落格的 30B 為準；英文 WER 官方部落格的 5.33% 與模型卡對照表的 4.71%（9 個公開英文集平均）口徑不同，不可混為同一數字；Artificial Analysis 的 2.8% 為並列第一（Voxtral Small 同為 2.8%，次級整理有 2.81% 對 2.77% 的細分說法），「第一」應讀為並列。授權據次級整理為 OpenMDW-1.1（可商用），官方部落格本次查驗段落未明載授權全文，商用前以模型卡為準。Granary v2 的 463,062 小時是公開清單規模，音檔須依各語料原始授權另行下載，不等於一次下載 46 萬小時音檔；且官方明言該數字描述的是資料集發布，不是 Transcribe 的完整訓練混合比例。

* **[Whistle (Cactus Compute)](https://cactuscompute.com/blog/whistle)** `[2026-10]` 🔥 `[端側ASR]` `[超輕量]` `[CPU推理]` `[語音工具調用]` `[量化]`
  * **核心優勢**：**16.9MB 單檔、純 CPU、零依賴：比 Whisper base 小 8.6 倍，首 token 快 6.6 倍、解碼快 5 倍。** Cactus Compute 開源（Apache 2.0），2–4 bit 量化壓進單一 .cact 檔；與自家工具調用小模型 Needle 共用同一個 C++ 引擎，一個二進制就能「語音直接變結構化工具調用」，不用第二套運行時。官方實測（M4 Pro、10 秒音訊）：首 token 11.1ms（Whisper base 73.2ms）、解碼 1319 tok/s（266）。17 個編譯目標含 RISC-V、MIPS、WebAssembly。
  * **解決痛點 / 推薦場景**：**語音上雲，隱私和延遲兩頭堵；幾百 MB 的模型又塞不進手錶和單片機。** 架構取捨很聰明：編碼器 8 層全程跑滿（非因果、整段一起看），解碼器深度可裁（2 層起，載入時選），編碼器 K/V 只投影一次、5 路 beam 共用。一次做三件事：整句轉錄、詞級時間戳加概率、語音 embedding 輸出（每 80ms 一幀），還支援關鍵詞偏置。WER 對 Whisper base 三勝三負（LibriSpeech、SPGISpeech、Earnings-22、FLEURS 贏；TED-LIUM、AMI、MLS 輸），贏面主要在體積與速度。極度適合**穿戴／智慧家居／車載的端側語音控制**、**離線聽寫**、**語音直達工具調用**。⚠️ 全部數字為廠商自評、尚無第三方真機復測；單次最長 30 秒，長聽寫要自己切；延遲數字對應哪一檔解碼器深度官方未明說。
  * **資源**：[🌐 官方模型頁](https://cactuscompute.com/blog/whistle)

* **[Meta Muse Voice Transcribe](https://ai.meta.com/blog/)** `[2026-09-01]` 🔥
  * **核心優勢**：**MSL 首款即時音訊感知模型，一個模型吃掉 ASR＋說話人分離＋端點檢測三條管線！** Meta Superintelligence Labs 2026-09-01 發布。單一自回歸模型以 80ms 為單位即時處理音訊，無需後處理。核心創新是 RL 訓練的「自適應延遲」：有信心的詞立刻輸出、有歧義的詞再多等幾十毫秒，在速度／準確率權衡上達到新 Pareto 前沿。實測 WER 3.1%、語音結束後 0.16 秒輸出最終稿，登頂 Artificial Analysis 流式語音辨識榜；公開說話人分離基準同樣第一名。支援 20+ 說話人即時分離、小時級長音訊不截斷、70+ 語言訓練（首發 25 個深度驗證）、語句內外語碼切換，以及語言／關鍵詞／上下文偏置提升專有名詞準確率。透過 Meta Model API（$0.18／小時音訊）、Meta AI for Mac 內建聽寫、Muse Code 三個渠道提供。
  * **解決痛點 / 推薦場景**：**徹底終結傳統「ASR＋Diarization＋VAD 三模型串聯」的延遲疊加與錯誤傳遞。** 早期系統端點檢測誤判會導致 ASR 提前截斷或延遲，原生集成消除了這個誤差源；固定延遲窗口無法區分簡單詞與困難詞的困境也被 RL 自適應延遲解決。極度適合**多人會議即時轉寫**、**電話客服語音分析**、**訪談／播客逐字稿**、**智慧眼鏡即時字幕**等需要「邊說邊出字＋誰說的＋說完沒」的場景。（⚠️ API 服務、非開源；API 只回傳說話人回合級時間戳、不含逐詞信心分數與情緒偵測）
  <br>`[即時串流ASR]` `[說話人分離]` `[端點檢測]` `[自適應延遲]` `[語碼切換]` `[上下文偏置]`
  * **資源**：[📝 Meta AI Blog](https://ai.meta.com/blog/) | [🐦 Zuckerberg 原推](https://x.com/finkd) | [📖 Meta Model API](https://developer.meta.com/ai/)（model id：`muse-voice-transcribe-1.0`）
  * **查證狀態**：原文將本模型與 Qwen3-ASR-1.7B 橫向對比：需要說話人分離＋端點檢測→選 Muse；需要本地部署＋數據隱私或中文方言→選 Qwen3-ASR。另原文寫「每個字都帶說話人標籤」，與官方文件「說話人回合級時間戳」有出入。


* **[VibeVoice Family](https://github.com/microsoft/VibeVoice)** `[2026-01-30]` 🔥 *(35k Stars)*
  * **核心優勢**：**開源語音界的「桌子翻轉者」，首創 7.5Hz 超低幀率語音 Tokenizer 技術！** 微軟出品的顛覆性系列模型，包含 ASR (7B)、TTS (1.5B) 與 Realtime (0.5B)。其核心突破在於將語音壓縮率提升 99%，在極低計算量下保留高品質聲學細節。Realtime 版本首音延遲僅 **300ms**，效能直接對標 GPT-4o 語音模式。
  * **解決痛點 / 推薦場景**：**徹底瓦解商業語音 API 每百萬 Token 收費 64 美元的定價邏輯。** 完美解決了企業在導入語音 AI 時擔心的「資料外流」、「API 限速」與「昂貴成本」三大痛點。非常適合建構本地化的企業語音輸入法、7×24 小時無人語音客服，以及對延遲極度敏感的即時語音翻譯系統。
  * **資源**：[🐙 GitHub](https://github.com/microsoft/VibeVoice) | [📄 ASR 技術報告 (arXiv)](https://arxiv.org/pdf/2601.18184) | [🤗 HF Transformers 整合](https://huggingface.co/microsoft)

* **[VibeVoice-ASR-BitNet](https://github.com/microsoft/VibeASR.cpp)** `[2026-07-23]` 🔥 `[CPU極速即時轉寫]` `[BitNet三值量化]` `[1.58GB極致壓縮]` `[跑贏Whisper.cpp]` `[60分鐘長音訊]`
  * **核心優勢**：**打破語音大模型對 GPU 的硬體依賴，微軟研究院開源首個在普通 CPU 上以 3 個線程達成實時轉寫（RTF < 1）的端側語音識別神作！** 論文（arXiv:2607.21075）採用分開量化策略：針對 IO 密集型的 7.5Hz 連續 VAE Tokenizer 進行全流水線 INT8（I8_S）量化與算子融合；針對權重密集型的主體 Transformer 解碼器（基於 Qwen2.5-1.5B），透過 BitNet 將權重壓至三值 2-bit（I2_S），並在敏感的 Embedding 與 LM head 保留 Q6_K 混合精度。搭配漸進式量化感知訓練（Progressive QAT），將原 4.62GB 模型壓縮 2.9 倍至僅 **1.58GB**。在普通 x86/ARM CPU 上 3 線程即可實時出字（AMD EPYC 7V13 上 RTF=0.77，Apple M4 達 0.52），速度比同尺寸 Whisper.cpp 快 **1.6–2.3 倍**，且相對 7B 基線僅退化 1–4% 絕對 WER（MLC-EN 達 8.25%），DER 說話人分離錯誤率顯著優於 Gemini-2.5-Pro 與 Gemini-3-Pro。
  * **解決痛點 / 推薦場景**：完美解決了傳統語音轉寫「長音訊需切片導致上下文斷裂與語者混淆」、「雲端 API 具隱私合規與高昂成本門檻」，以及「本地大模型依賴昂貴 GPU、純 CPU 慢到無法使用」的三大落地痛點。 依托 64K 上下文窗口支援 60 分鐘長音訊端到端一次吞入，同步輸出「誰在什麼時候說了什麼（說話人、時間戳與文字內容）」。極度適合**不能聯網且預算敏感的法務庭審/醫療問診/採訪逐字稿本地歸檔**、**無 GPU 環境的邊緣設備/工控機與個人筆電離線會議轉錄**，以及**跨國多語言（英/中/法/義/韓/葡/越）長音訊離線批處理系統**。
  * **資源**：[🐙 GitHub 官方倉庫 (VibeASR.cpp)](https://github.com/microsoft/VibeASR.cpp) | [📄 arXiv 技術報告 (2607.21075)](https://arxiv.org/abs/2607.21075) | [🤗 HuggingFace 模型權重](https://huggingface.co/microsoft/VibeVoice-ASR-BitNet) | [🌐 在線 Demo](https://huggingface.co/spaces/microsoft/vibevoice-asr-bitnet-demo) | [📦 VibeVoice 家族主頁](https://github.com/microsoft/VibeVoice)

* **[VibeVoice-ASR-Streaming (Microsoft)](https://arxiv.org/abs/2609.02812)** `[2026-09]` 🔥 `[流式ASR]` `[說話人歸屬]` `[端到端]` `[Speech-LLM]` `[即時轉寫]`
  * **核心優勢**：**邊聽邊寫還邊標人：一個模型流式輸出「誰說了什麼」，不再需要獨立的 diarization 階段。** 微軟開源（MIT），在 VibeVoice-ASR 之上把語音塊與帶標籤文本交錯塞進同一條自回歸序列：2.9 秒一塊、固定 0.5 秒前瞻，歷史語音與轉寫全程留在上下文裡，幾分鐘前出現過的人再開口仍是同一個標籤。開源 1.5B 與 7B 權重（Qwen2.5 骨幹）。7B 在五組評測的純識別平均錯誤率 24.66，勝過 Gemini 3.5 Transcribe Live（25.23）與 GPT Realtime Whisper（39.31）；13 個說話人歸屬設定中 12 個最佳或並列最佳，歸屬延遲僅 2.00 秒（Azure 實測 8.21 秒、Google 首次標籤 9.12 秒且事後還會回改）。
  * **解決痛點 / 推薦場景**：**傳統管線把 ASR 和說話人日誌拆成兩攤：離線統一模型要等整段錄音，雲端流式服務標籤給得晚又會事後修訂，下游 Agent 沒法即時反應。** 消融也講清了代價：流式化讓 cpWER/cpCER 退化 5 至 7 點；塊越大、模型越大，賺回的主要是說話人證據而非詞彙證據。極度適合**即時會議字幕與紀錄**、**多人語音 Agent**、**即時訪談轉寫**。⚠️ 開源權重僅 22-frame（2.9 秒）配置，首包延遲約 3.5 秒；單次 session 最長約 8 分鐘、僅 10 種語言（受對齊器限制）、長時間多人重疊說話會退化，且上下文不壓縮、成本隨時長線性增長。
  * **資源**：[📄 技術報告 (arXiv:2609.02812)](https://arxiv.org/abs/2609.02812) | [🐙 GitHub (microsoft/VibeVoice)](https://github.com/microsoft/VibeVoice)

* **[MAI-Transcribe-2 (Microsoft MAI)](https://microsoft.ai/)** `[2026-09]` 🔥 `[商業ASR API]` `[多語轉寫]` `[說話人分離]` `[批次轉寫]` `[性價比]`
  * **核心優勢**：**閉源商業轉寫的新標竿：90 分鐘音頻連說話人分離約 15 秒轉完，每小時只要 0.1 美元。** 微軟自研 MAI 家族（非 OpenAI 線），2026-09-03 上架 Foundry。FLEURS 60 語平均 WER 5.2%，官方稱排第一（壓過 GPT-Transcribe、Gemini 3.5 Transcribe、Scribe v2、Whisper Large V3）；第三方 Artificial Analysis 實測 AA-WER 2.0%、總排名第二（僅次於阿里的免費預覽版），中位速度 410 倍即時，官方稱比 GPT-Transcribe 快 10 倍。功能全配：60 語自動偵測、中英夾雜 code-switching、說話人分離、詞級時間戳、整潔稿/逐字稿雙模式、關鍵詞偏置。10 月再推 Streaming 版（2.5% WER、$0.54/小時）。
  * **解決痛點 / 推薦場景**：**大量錄音要轉寫時，人工速記一小時幾十到上百元、開源模型自架又要養 GPU 與管線。** MAI-Transcribe-2 用 API 把單價打到 $0.10/小時（2026 年底前優惠價），速度讓「轉寫等待」從流程裡消失。極度適合**Podcast 與課程批量轉寫**、**客服中心通話紀錄**、**多語會議歸檔**。⚠️ 閉源雲端 API，音頻必須上傳微軟雲，機密錄音先過合規；5.2% 是 60 語平均（上一代 43 語時為 3.7%，擴語種拉高了平均），單一語種表現要自己實測；$0.10 為限時優惠價、之後可能調整。
  * **資源**：[🌐 微軟 AI 官網（Playground 免費試用）](https://microsoft.ai/) | [📰 eWeek 發布報導](https://www.eweek.com/news/microsoft-10-cent-ai-transcription-mai-transcribe-2/)

* **[Nemotron 3.5 ASR (0.6B 流式語音辨識)](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)** `[2026-06]` 🔥
  * **核心優勢**：**打破串流延遲極限，單一權重吃透 40 國語言的流式語音高鐵！** NVIDIA 釋出的 0.6B 輕量級 ASR 模型，採用 Cache-Aware FastConformer-RNNT 架構，徹底捨棄重算負擔，將最低分塊延遲 (Chunk Delay) 壓縮至驚人的 80ms。更強大的是它自帶原生標點符號與大小寫輸出，並支援 `target_lang=auto` 進行即時多語種混合偵測。
  * **解決痛點 / 推薦場景**：**完美解決了傳統 Whisper 串流「延遲過高無法即時對話」、「需要額外模型處理標點與語種」的致命痛點。** 由於不依賴多模型拼裝且資源消耗極低，極度適合企業開發者打造**全雙工語音 Agent (Voice Assistant)**、**高併發跨國呼叫中心 (Call Center)**、**車載即時語音助手**與**會議即時多語字幕系統**。
  * **資源**：[🤗 Hugging Face 模型權重](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | [🌐 NVIDIA 開發者總入口](https://developer.nvidia.com/nemotron)
  `[超低延遲]` `[流式ASR]` `[原生標點]` `[多語種支援]`

* **[Voxtral Realtime (4.4B)](https://arxiv.org/pdf/2602.11298)** `[2026-02-28]` 🔥
    * **核心優勢**：**打破「低延遲與高精度」互斥魔咒的開源即時 ASR 霸主**。由 Mistral AI 採用 Apache 2.0 開源，創新導入全因果音訊編碼器 (Causal Audio Encoder) 與 Ada RMS-Norm 架構。在 **480ms 的亞秒級延遲下，辨識精準度直接打平 Whisper 離線模型**；更在工程端深度整合 `vLLM`，支援異構 KV 快取與 WebSocket 全雙工即時推理。
    * **解決痛點 / 推薦場景**：**徹底解決傳統離線模型（如 Whisper 滑動窗口）硬改為流式推理時精準度暴跌的痛點，以及生產環境中長文本泛化能力弱的瓶頸**。單一模型即可動態切換延遲檔位（80ms\~2400ms），支援 13 種語言。是打造**高併發即時字幕**、**同聲傳譯 (AI 口譯)**、**低延遲全雙工語音助理**的工業級首選。<br>`[亞秒級延遲]` `[vLLM原生支援]` `[Apache 2.0 完全開源]`
    * **資源**：[📄 官方論文](https://arxiv.org/pdf/2602.11298) | [🐙 GitHub (Mistral AI)](https://github.com/mistralai)

- **2026-02-04 Voxtral (Mistral)**
  - **說明**：Mistral 開源語音模型 Voxtral Mini 4B Realtime；在 480ms 延遲下英語短音頻 WER 為 8.47%，與離線 Whisper（8.39%）幾乎持平。GPT-4o mini Transcribe 均被歸類為"實時API"模型，同類流式模型 Nemotron Streaming 在 560ms 延遲下 WER 為 9.59%，差距明顯。支援的 13 種語言：英語、中文、西班牙語、法語、德語等。
  - **資源**：[📝 公眾號解讀](https://mp.weixin.qq.com/s/5fG_xOrPIsXCs5sNiFidMQ) | *(2025-07-16 舊版：[Small 24B](https://huggingface.co/mistralai/Voxtral-Small-24B-2507) / [Mini 3B](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) / [📝 中文解讀](https://zhuanlan.zhihu.com/p/1928945056955471125))* | [🌐 線上即時 Demo](https://huggingface.co/spaces/mistralai/Voxtral-Mini-Realtime) | [📖 Mistral 官方 API 控制台](https://console.mistral.ai/build/audio/speech-to-text)
  * **[Voxtral-Mini-4B-Realtime 🤗 HuggingFace](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)** `[2026-02]` 🔥 `[原生串流]` `[極低延遲]` `[端側部署]`
  * **核心優勢**：**打破「低延遲與高精度」互斥魔咒的開源 ASR 霸主，4B 參數達成低於 500ms 的極致即時轉錄！** Mistral AI 發布的新一代語音模型，採用原生串流架構與自訂因果音訊編碼器。在僅 480 毫秒的延遲下，其辨識精準度直接媲美甚至超越領先的離線 Whisper 模型。完全 Apache-2.0 授權，且支援動態配置延遲範圍（240ms 至 2.4s），吞吐量高達 >12.5 tokens/s。
  * **解決痛點 / 推薦場景**：**完美解決了傳統離線模型（如 Whisper 滑動窗口）硬改為流式推理時「精準度崩盤」的痛點，並以極低硬體門檻瓦解雲端 API 的高昂成本。** 它能在一般的邊緣運算設備上流暢運行，極度適合企業打造**高併發即時會議/直播字幕**、**低延遲全雙工語音助理**、以及將機密音檔留在本地進行**高隱私即時轉寫**的工業級首選。

* **[Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)** `[2026-03-28]` 🔥
  * **核心優勢**：**20 億參數塞進瀏覽器，準確率正式碾壓 Whisper Large v3！** Cohere 釋出的 2B 參數 SOTA 語音模型 (cohere-transcribe-03-2026)，採用 Conformer 編碼器與輕量 Transformer 解碼器架構。它以 5.42% 的平均詞錯率 (WER) 登頂 HuggingFace Open ASR 排行榜，超越 OpenAI Whisper Large v3 (6.41%)。最震撼的是，透過 WebGPU 與 ONNX Runtime，它能直接在網頁瀏覽器內免安裝本地執行，1 小時的錄音僅需約 100 秒即可轉錄完畢 (約 36 倍即時倍率)。
  * **解決痛點 / 推薦場景**：**徹底解決機密音檔「上傳雲端」的隱私疑慮與伺服器部署的高昂算力成本。** 由於完全在終端瀏覽器本地運行，音頻不上傳伺服器，是處理敏感採訪、內部會議等極機密資料的最佳開源方案 (Apache 2.0 可商用授權)。模型也在 vLLM 獲得首日支援與最佳化，語音推理吞吐量最高提升 2 倍，企業自託管部署同樣強悍。**⚠️ 避坑指南**：目前版本不支援時間戳與說話人分離，需手動指定語言，且在噪音環境下易產生幻聽，強烈建議搭配 VAD 前端處理使用。
  * **資源**：[🐙 官方模型](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | [🌐 官方介紹](https://cohere.com/blog/transcribe) | [📦 ONNX 瀏覽器版本](https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX) | [⚙️ vLLM 優化 PR](https://github.com/vllm-project/vllm/pull/38120)

- **2025-12-23 MedASR**
  - **說明**：Google 發布醫學語音辨識模型。
  - **資源**：[🤗 HuggingFace](https://huggingface.co/google/medasr)
- **[2025-11-15] Omnilingual-ASR**
  - **資源**：[🐙 GitHub](https://github.com/facebookresearch/omnilingual-asr) | [🌐 DEMO](https://aidemos.atmeta.com/omnilingualasr/language-globe)

- **2025-08-10 Canary-1b-v2**
  - **說明**：NVIDIA 發布多語種語音 AI 開放資料集與模型。
  - **資源**：[🤗 HuggingFace](https://huggingface.co/nvidia/canary-1b-v2) | [📝 中文解讀](https://zhuanlan.zhihu.com/p/1952436345222993067)

- **2025-08-08 Parakeet-tdt-0.6b-v3**
  - **說明**：1秒轉錄1小時音訊！輝達最強開源模型。
  - **資源**：[🤗 HuggingFace](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [📝 媒體報導](https://hk.finance.yahoo.com/news/1%E7%A7%92%E8%BD%89%E9%8C%841%E5%B0%8F%E6%99%82%E9%9F%B3%E8%A8%8A-%E8%BC%9D%E9%81%94%E9%87%8D%E7%A3%85%E9%96%8B%E6%BA%90%E8%AA%9E%E9%9F%B3%E8%AD%98%E5%88%A5%E6%9C%80%E5%BC%B7%E6%A8%A1%E5%9E%8Bparakeet-075846970.html)

- **2025-07-02 OpusLM**
  - **說明**：CMU 發布統一語音辨識、合成、文字理解的大模型。
  - **資源**：[🤗 HuggingFace](https://huggingface.co/espnet/OpusLM_7B_Anneal) | [📝 中文解讀](https://mp.weixin.qq.com/s/XCgBTgfOs8y_fFFEEMrW-w)

- **2025-05-06 VITA-Audio**
  - **說明**：快速交錯跨模態令牌生成。
  - **資源**：[📚 DeepWiki](https://deepwiki.com/VITA-MLLM/VITA-Audio) | [📄 AlphaXiv](https://www.alphaxiv.org/zh/overview/2505.03739)

---

#### ⏱️ Whisper 變體與串流應用工具 (Streaming & Tools)

* **[Moonshine Voice](https://github.com/moonshine-ai/moonshine)** `[2026-05]` 🔥
  * **核心優勢**：**樹莓派也能流暢運行的即時 ASR 神作，實時處理速度輾壓 Whisper 100 倍！** 專為邊緣設備 (Edge Devices) 打造，Tiny 模型經 INT8 量化後僅佔 50MB 記憶體 (約 27M 參數)。獨創「無填充輸入 (Zero-padding)」與「流式快取」技術，打破固定視窗算力浪費，且 Medium 模型的詞錯誤率 (WER 6.65%) 甚至越級擊敗了龐大的 Whisper Large v3 (7.44%)。
  * **解決痛點 / 推薦場景**：**徹底解決傳統開源 ASR 模型「延遲過高無法即時對話」、「極度吃硬體算力」，以及「依賴雲端 API 導致機密外洩」的三大致命痛點。** 完全本地端離線運行 (MIT 協議免費商用)，極度適合打造**醫療看診逐字稿**、**機密企業內部會議即時字幕**，以及算力受限的**穿戴式裝置 (Wearables)** 與 **Raspberry Pi 物聯網智慧音箱**。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/moonshine-ai/moonshine) | [🤗 HuggingFace 權重與範例](https://huggingface.co/moonshine-ai)
  `[邊緣運算首選]` `[100倍極速]` `[純本地隱私]` `[取代Whisper]`

* **[WhisperPipe](https://www.google.com/search?q=https://pypi.org/project/whisperpipe/)** `[2026-04]` 🔥
  * **核心優勢**：**打破 Whisper 串流「越跑越卡、記憶體爆炸」的魔咒，首創資源恆定的極低延遲（89ms）即時語音轉寫管線！** 這項工程黑科技完全不更動 Whisper 模型底層，而是透過獨創的「雙緩衝區設計」與「兩段式提交策略」，精準裁剪無效的歷史音訊。不僅將 GPU 峰值記憶體暴降 48%，更創下連續運行 150 分鐘「記憶體零增長」的驚人紀錄，徹底消除超線性運算的硬體負擔。
  * **解決痛點 / 推薦場景**：**完美解決傳統 Whisper 在長時會議與即時語音中「上下文漂移導致字幕瘋狂閃爍」以及「硬體資源消耗失控」的致命痛點。** 內建 Python 回調函數 (Callback) 介面，能無縫整合 LLM 進行對話中斷與恢復。極度適合用於打造**全雙工語音 Agent (Voice Assistant)**、**24 小時高併發即時字幕系統**，以及部署於算力受限的**邊緣運算會議盒子**。
  * **資源**：[📦 PyPI 套件](https://pypi.org/project/whisperpipe/) | [📄 官方論文 (arXiv:2604.25611)](https://arxiv.org/abs/2604.25611) | [📝 快速安裝指南](https://pypi.org/project/whisperpipe/%23description)
  `[極低延遲]` `[串流管線]` `[記憶體零增長]` `[Agent實時交互]`

* **[Sherpa-ONNX Android Agent](https://github.com/coder-brzhang/funasr-agent)** `[2026-04-18]` 🔥
  * **核心優勢**：**地表最強 Android 離線語音助手實作範例，整合流式 ASR 與 Silero VAD**。利用 `sherpa-onnx` 框架與 `Paraformer` 雙語模型，實現完全「純離線」的邊說邊出字體驗。僅需 15MB 的 AAR 核心庫與 int8 量化模型，即可在安卓中端設備達成 \<300ms 的極致響應，並具備模糊指令匹配能力。
      * **解決痛點 / 推薦場景**：**解決了離線環境下語音助手「聽不懂」與「反應慢」的雙重挑戰**。透過 VAD 自動人聲檢測免除按鈕操作，是打造隱私優先、低功耗、免聯網 AI 語音助理（如智慧家居中樞、車載語音、Wear OS 設備）的教科書級參考。
  * **資源**：[🐙 GitHub](https://github.com/coder-brzhang/funasr-agent) | [📝 深度實作教學](https://mp.weixin.qq.com/s/DOm_hg6DWA_OjcsLuUQ9Hw) | [📄 Paraformer 論文](https://arxiv.org/abs/2206.08317)

- **2025-08-29 WhisperLiveKit**
  - **說明**：讓即時語音轉寫絲滑得不像話的神器。
  - **資源**：[🐙 GitHub](http://github.com/QuentinFuxa/WhisperLiveKit) | [📝 中文解讀](https://zhuanlan.zhihu.com/p/1944712252512010607)

- **2025-08-27 CarelessWhisper**
  - **說明**：微調 Whisper 實現低延遲串流識別，效果接近非串流式。
  - **資源**：[🐙 GitHub](https://github.com/tomer9080/CarelessWhisper-streaming) | [📝 中文解讀](https://zhuanlan.zhihu.com/p/1977136140139141051)

- **2025-06-06 speakr**
  - **說明**：開源轉錄工具，支援 AI 生成內容。
  - **資源**：[🐙 GitHub](https://github.com/murtaza-nasir/speakr) | [📝 中文解讀](https://cloud.tencent.com/developer/news/2645205)

---

### 📦 經典模型與開發套件庫 (Classic Toolkits)

- **Whisper Family (OpenAI)**

  - **[OpenAI Realtime API 低延遲語音架構解析](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/)** `[2026-05]` 🔥
    - **核心優勢**：**揭開 ChatGPT Voice 不到 0.3 秒極速對話的底層秘密！** OpenAI 官方技術團隊釋出的架構設計深度解析。有別於傳統 WebRTC 依賴的 SFU 與 TURN 架構，OpenAI 首創了「Relay (極輕量無狀態轉發層) + Transceiver (通話狀態處理層)」的雙層設計。透過將路由資訊編碼進 WebRTC 自帶的 ICE ufrag 機制，實現了「首包即路由 (零資料庫查詢延遲)」，並將全球節點的公網暴露面大幅縮小，結合 Go 語言的底層記憶體優化，徹底打破了語音通話的延遲物理極限。
    - **解決痛點 / 推薦場景**：**完美解決了傳統語音 AI 應用中「因網路傳輸與協定解析造成明顯停頓，導致對話體驗極不自然」的致命痛點。** 這是企業資深架構師在設計**全球化高併發 AI 語音通話系統**、**次世代全雙工語音 Agent 底層網路**，以及評估底層編解碼與網路中繼方案 (Relay/Transceiver) 時，無比珍貴的工業級架構指南。
    - **資源**：[📝 OpenAI 官方技術部落格](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/)
    `[WebRTC優化]` `[超低延遲]` `[語音網路架構]` `[OpenAI官方解析]`

  - [**Whisper**](https://openai.com/research/whisper): OpenAI 開源準確率最高的通用模型。

  - [**WhisperLive**](https://github.com/collabora/WhisperLive): 免費即時語音轉文字工具。

  - [**Distil-Whisper**](https://github.com/huggingface/distil-whisper): 輕量級 AI 的強大力量。

  - [**Insanely-Fast-Whisper**](https://github.com/Vaibhavs10/insanely-fast-whisper): 超快速辨識腳本。
    - [📝 公眾號解讀 | 2.5 小時音訊只需 98 秒轉錄](https://mp.weixin.qq.com/s/D2qBINl2m45IQsG5jJ08WA)

  - [**WhisperX**](https://github.com/m-bain/whisperX): 強化的時間戳記與說話者識別。

  - [**Fine-tune Whisper**](https://huggingface.co/blog/zh/fine-tune-whisper): 微調教學。

- **FunASR (阿里達摩院)**
  - [Github](https://github.com/alibaba-damo-academy/FunASR) | [離線轉寫 SDK](https://zhuanlan.zhihu.com/p/642807244)

- **WeNet (58同城)**
  - [Paper](https://arxiv.org/pdf/2102.01547.pdf) | [落地方案](https://zhuanlan.zhihu.com/p/573133117)

- **Other Toolkits**
  - [**PaddleSpeech**](https://github.com/PaddlePaddle/PaddleSpeech)
  - [**Speech Brain**](https://github.com/speechbrain/speechbrain)
  - [**Kaldi 2 (k2)**](https://github.com/k2-fsa/k2)

<details>
<summary><b>🎙️ 2020/03-2021/01 開發心得：ASR 語音辨識的拓荒與踩坑</b></summary>
<br>

語音辨識技術（Automatic Speech Recognition, ASR / Speech To Text, STT），其目標是讓電腦自動將人類語音轉換為相應的文字。這是一門極度跨領域的深水區，涵蓋了訊號處理、圖型識別、機率論、發聲與聽覺機理以及人工智慧。*(註：ASR 的重點是辨識「內容說了什麼」，這與辨識「是誰說的」說話人辨識 / Speaker Verification 完全不同！)*

<blockquote>
  <b>🛠️ 框架與 API 的神農嚐百草</b><br>
  當時為了搞定 ASR，跟小夥伴們幾乎把市面上的方案全測過了一輪！我們嘗試過 NEMO、Kaldi、MASR、VOSK、wav2vec，也串接過 Google、Azure 等商用 API，更別說後來陸續冒出來的 SpeechBrain、出門問問的 WeNet 跟騰訊 PIKA 等。每一種演算法架構都各有優缺點，實際落地的效果也是如人飲水，冷暖自知。
</blockquote>

<blockquote>
  <b>📊 數據痛點：找不到靠譜的「台灣口音」</b><br>
  搞語音辨識，聲學模型 (AM) 搭配語言模型 (LM) 是基本功，但最大的死穴在於「開源數據庫」。目前公開已知可訓練的中文數據（如：<code>Magic-Data_Mandarin-Chinese-Read-Speech-Corpus</code>、<code>aidatatang</code>、<code>aishell-1</code> 到 <code>aishell-4</code>）大約有 2000 多小時。但可惜的是，這些幾乎全是<b>中國發音與用語</b>，至今仍缺乏較靠譜的台灣在地數據。而且說實話，若真想達到「商用級別」，訓練數據量至少得破萬小時才算及格。
</blockquote>

<b>💡 應用場景與進階延伸</b>
<ul>
  <li><b>基礎落地</b>：語音撥號、語音導航、室內智慧家電控制、語音文件檢索、簡單的聽寫資料錄入等。</li>
  <li><b>高階複合應用</b>：將 ASR 結合其他 NLP 技術（如機器翻譯）與語音合成（TTS）技術，即可構建出如「即時語音到語音的翻譯 (Speech-to-Speech Translation)」等更加複雜且強大的應用。</li>
</ul>

</details>

---

### 🛠️ [ASR 後處理與文本糾錯 (ASR Post-Processing & Correction)](https://www.twman.org/AI/NLP/Correction.html)

* **[S1-mini (Superwhisper)](https://huggingface.co/superwhisper/s1-mini)** `[2026-10]` 🔥 `[ASR後處理]` `[文本歸一化]` `[ITN]` `[端側部署]` `[Qwen3微調]`
  * **核心優勢**：**ASR 的最後一公里：0.6B 專用小模型把「聽到什麼寫什麼」洗成「能直接貼出去的文字」。** Superwhisper 開源（Apache 2.0 加署名條款），基座 Qwen3-0.6B（596M 唯一參數）微調成單一轉換任務：刪填充詞、解口誤與自我糾正（friday no wait → Thursday）、補標點大寫、口語數字日期金額信箱轉書面式（twenty three thousand → $23,450）。7,519 個英語用例 94.8% token 準確率；Q4_K_M 量化僅 462 MiB，筆電 CPU 可跑。控制全靠輸入首行三軸控制線：語體四檔（casual 到 formal）×結構（prose/lists）×場景（general/email），任意組合都訓練過。
  * **解決痛點 / 推薦場景**：**規則腳本蓋不住語言的複雜，大模型重寫又太重太慢。** 會議紀要滿屏口頭禪、字幕台詞沒法讀、聽寫落盤不規範，都是同一個缺口。S1-mini 只做歸一化這一件事：純填充詞輸入回空字串（下游可當無效內容處理）、列表至少三項才觸發、系統提示詞須逐字照抄。極度適合**聽寫 App**、**會議紀要工具**、**即時字幕**、**語音編輯器**的 ASR 後處理環節。⚠️ 整合第一大坑：必須設 `enable_thinking=False`，漏了只會吐空 think 塊、完全沒輸出；目前僅英文（v1），中文用不上。
  * **資源**：[🤗 Hugging Face](https://huggingface.co/superwhisper/s1-mini) | [🤗 GGUF 版](https://huggingface.co/superwhisper/s1-mini-GGUF) | [🌐 官網](https://superwhisper.com)

* **[Generative-Annotation-NEC (SS+GL)](https://github.com/L6-NLP/Generative-Annotation-NEC)** `[2026-04-18]` 🔥
  * **核心優勢**：**華為開源的 ASR 命名實體糾錯 (NEC) 終極方案，徹底解決「音似形異」的轉寫災難**。捨棄傳統依賴「文字拼寫相似度」的編輯距離法，創新提出 SS+GL 架構：先透過「聲音指紋 (Speech-based Selection)」檢索正確實體，再利用大模型進行「生成式標註 (Generative Labeling)」。能精準將「米德仲尼」糾正為「Midjourney」、「01X」糾正為「靈耀X」。
  * **解決痛點 / 推薦場景**：**完美解決通用 ASR（如 Whisper）或第三方雲端語音 API，在遇到專業術語、最新科技詞彙或中英夾雜時辨識崩壞的痛點**。採用「生成後糾正」的解耦架構，**隨插即用**，無須改動底層 ASR 引擎。是打造**高精度醫療/法律會議紀錄**、**企業私有領域語音知識庫**，以及**防過糾錯 (Anti-Overcorrection) 文本清洗管線**的工業級利器。
  * **資源**：[🐙 GitHub (程式碼與資料集)](https://github.com/L6-NLP/Generative-Annotation-NEC) | [📄 官方論文](https://arxiv.org/pdf/2508.20700)

---

## Speaker-Recognition
**🗣️ Speaker Recognition (聲紋辨識)**

> **抗噪特徵萃取是提升語者驗證準確率的核心。** 採用 ECAPA-TDNN 等深度神經網絡架構，在訊噪比 (SNR) 低於 5dB 的極端環境下，等錯率 (EER) 仍可維持在 1.5% 以下，確保金融級聲紋辨識的安全要求。

> [🌐 更多資源](https://www.twman.org/AI/ASR/SpeakerRecognition)

> **💡 核心觀念**：語音辨識 (ASR) 是破解「說了什麼」，而聲紋識別 (Speaker Recognition) 則是破解「**是誰說的**」。透過提取聲音中的生物特徵（聲紋），實現說話人身份的驗證與辨識。

### 1. 主流開源框架與模型 (Open Source Frameworks)

* **Wespeaker**：目前產業界極受歡迎的生產級聲紋辨識開源工具包。[📄 AlphaXiv 論文](https://www.alphaxiv.org/zh/overview/2210.17016v2) | [📝 v1.2.0 發布說明](https://zhuanlan.zhihu.com/p/645726183)

* **SincNet**：一種直接處理原始音訊波形 (Raw Waveform) 的深度學習架構，能有效提取具備物理意義的聲學特徵。[📄 AlphaXiv 論文](https://www.alphaxiv.org/zh/overview/1808.00158v3)


* **[MECT / AntSpeaker (螞蟻集團)](https://arxiv.org/abs/2609.24061)** `[2026-09]` 🔥 `[聲紋識別]` `[MoE架構]` `[流式推理]` `[身份核驗]` `[輕量模型]`
  * **核心優勢**：**首次把 MoE 搬進全監督聲紋識別：僅 9.57M 參數，VoxCeleb 三個測試集 minDCF 0.012/0.026/0.048 刷新 SOTA，連 W2V-BERT 2.0 預訓練大方案都贏。** 螞蟻 AI 身份智能團隊開源，CNN-Transformer 骨幹（承 ReDimNet2 的 reshape 連接再改良）把 MoE 插進 Transformer 的線性層，系統比較幀級/語句級 × 稠密/稀疏四種變體，最佳的幀級 Dense MoE（4 專家）只多 0.17M 參數就換來 EER/minDCF 平均相對提升 4.7%/7.8%；淺層專家還無監督自發分工：擦音塞擦音歸一個、元音歸另一個。
  * **解決痛點 / 推薦場景**：**聲紋核身要即時，但傳統模型整段音頻算完才出 embedding，短 chunk 流式一上精度就崩。** MECT 用因果化重訓練（左 padding、因果 mask、KV 與池化統計量雙緩存對齊離線結果）立起流式範式：chunk 砍到 100ms，Vox1-O/E/H 的 EER 仍守在 0.38%/0.60%/1.06%，而均值池化等土法同條件下崩到 7–12%。極度適合**支付級聲紋核身**、**智能眼鏡/車機/耳機的無感身份驗證**、**即時通話身分確認**。⚠️ SOTA 數字含 AS-Norm 與 QMF 後處理；已用於螞蟻聲紋核身支付為團隊宣稱。
  * **資源**：[📄 論文 (arXiv:2609.24061)](https://arxiv.org/abs/2609.24061) | [🐙 GitHub (AntSpeaker)](https://github.com/ant-research/AntSpeaker) | [🤗 Hugging Face](https://huggingface.co/AntResearch/AntSpeaker)

* **[SpeakerRPL V2](https://arxiv.org/abs/2604.13605)** `[2026-04]` 🔥 `[開放集聲紋]` `[少樣本微調]` `[極限低錯誤率]`
  * **核心優勢**：**打破聲紋辨識「防君子不防小人」的開放集漏洞，將等錯誤率 (EER) 壓縮至千分之一量級的 SOTA 神作！** 透過獨創的「LogitNorm + RPL 混合損失」與「自適應錨點 (Adaptive Anchors)」技術，模型能動態學習未知說話人的特徵邊界。在極少數語音樣本微調下，不僅防過度自信，更在具挑戰性的 Vox1-O* 開放集測試中，將 EER 從 1.72% 暴力降至 0.24%（相對降幅高達 93%）。
  * **解決痛點 / 推薦場景**：**完美解決了傳統聲紋系統在「僅有極少註冊語音」時，無法果斷攔截/拒絕陌生人（未知說話人）的致命痛點。** 透過其特徵值方差的智慧模型融合策略，大幅提升了少樣本微調的穩定性。這是打造**金融級電話客服防偽**、**高安全性企業語音門禁 (零樣本/少樣本註冊)**，以及進階**說話人日誌 (Speaker Diarization)** 任務的工業級算法首選。
  * **資源**：[📄 論文 (PDF)](https://arxiv.org/pdf/2604.13605v1.pdf) | *[🐙 官方程式碼即將開源]*

### 2. 實戰教學與開源資料集 (Tutorials & Datasets)
* **實作與原理指南**：
  * [ASV-Subtools 聲紋識別實戰](https://speech.xmu.edu.cn/2022/1124/c18207a465302/page.htm)
  * [深度學習在聲紋識別中的應用](https://yutouwd.github.io/posts/600d0d5d/)
  * [聲紋識別原理科普](https://www.zhihu.com/question/30141460)
  * [相關聲紋識別介紹匯整](http://xinguiz.com/category/#/声纹识别)
* **學術資源與資料集**：
  * [CN-Celeb-AV 多模態資料集](https://zhuanlan.zhihu.com/p/647786644)：極具挑戰性的真實場景中文聲紋庫。
  * [ICASSP 2023 說話人識別方向論文合集（一）](https://zhuanlan.zhihu.com/p/645560614)
  * [提高聲紋辨識正確率 更添防疫新利器 (國網中心 NCHC)](https://www.nchc.org.tw/Message/MessageView/3731?mid=43)

---

<details>
<summary><b>🗓️ 2020/03-2020/08 開發心得：聲紋識別的從零到一與踩坑實錄</b></summary>
<br>
投入約 150 天。通常我們是怎樣開始一個 AI 專案的研究與開發？

<blockquote>
  <b>🔍 R&D 前期調研 SOP (約耗時 30 天)</b><br>
  首先會盡可能把 3 年內的學術論文或比賽的 SOTA 都查過一輪，分工閱讀找到相關的數據集和開源實作。同時，我們會去盤點目前已有相關產品的公司（含新創）以及他們提交的專利（透過 Google Patents, Papers with Code, arXiv 等）。在聲紋識別這塊，對岸有非常多的新創公司，例如<b>「國音智能」</b>，在我們的研發過程中就一直被當作標竿目標。
</blockquote>

<blockquote>
  <b>🚧 數據獲取的「地理限制」與預處理地獄</b><br>
  在分享實驗結果前，必須先警告後人避免踩坑：上述很多中文聲紋數據集都放在對岸的百度雲盤等空間，<b>而百度是直接封鎖台灣 IP 的</b>，所以你打不開是非常正常的！另外，像 <code>VoxCeleb</code> 這種神級數據庫是被切成 7 份的，下載完再合併就要花上不少時間（相比之下 <code>aishell</code>、<code>CMDS</code>、<code>TIMIT</code> 就相對好處理多了）。
</blockquote>

<blockquote>
  <b>🧠 技術架構總結與 Kaldi 泥沼</b><br>
  聲紋技術的發展脈絡可簡單總結為三大核心：<br>
  1. <b>向量抽取 (Vector Extraction)</b>：i-vector, d-vector, x-vector 等。<br>
  2. <b>模型架構與調參</b>：CNN, ResNet 等深度學習架構。<br>
  3. <b>評分方式 (Scoring)</b>：LDA, PLDA (Probabilistic Linear Discriminant Analysis) 等組合。<br>
  我們當時也使用了 <code>Kaldi</code> 內附的功能，光是跟 Kaldi 搏鬥就投入了極大的時間和精力！其實跟 NLP 相比，聲紋識別雖然數據集難搞，但好處是聲音可以自行用程式「加工」做切割合併（Data Augmentation）。因為真實場景錄音通常很短，還得處理「非註冊聲紋 (Open-set)」的拒絕判定，前前後後在數據搭配評分模式上花費了龐大心血，是個不折不扣的大工程。
</blockquote>

<hr>

<b>📐 必備技術指標字典 (Evaluation Metrics)</b>
在聲紋領域，你必須看懂以下指標才能評估模型好壞：
<ul>
  <li><b>FRR (False Rejection Rate, 錯誤拒絕率)</b>：同類的兩人被系統誤判為「不同類」。FRR 為誤判案例在所有同類匹配案例中的比例。（把主人擋在門外）</li>
  <li><b>FAR (False Acceptance Rate, 錯誤接受率)</b>：不同類的兩人被系統誤判為「同類」。FAR 為接受案例在所有異類匹配案例中的比例。（放小偷進門）</li>
  <li><b>EER (Equal Error Rate, 等錯誤率)</b>：調整閥值 (Threshold)，當 FRR = FAR 時的數值稱為等錯誤率。<b>EER 越低，模型越強。</b></li>
  <li><b>ACC (Accuracy, 準確率)</b>：ACC = 1 - min(FAR + FRR)。</li>
  <li><b>ROC 曲線</b>：描述 FAR 和 FRR 間變化的曲線，X 軸為 FAR，Y 軸為 FRR。</li>
  <li><b>閥值 (Threshold)</b>：當系統計算出的相似度分數超過此閥值，才做出「接受 / 確認本人」的決定。</li>
</ul>

<b>⚡ 效能與速度指標</b>
<ul>
  <li><b>實時比 (RTF, Real Time Factor)</b>：衡量提取時間跟音訊時長的關係。例如：1 秒的運算能處理 80 秒的音訊，實時比就是 1:80。</li>
  <li><b>驗證比對速度</b>：平均每秒伺服器能進行的聲紋比對次數。</li>
</ul>

</details>

---

## Speech-Enhancement
**🎧 Speech Enhancement (中文語音增強與去噪)**

> **基於生成式 AI 的語音增強技術已超越傳統濾波器。** 結合深度學習的去噪模型，能在保留 95% 原始語音細節的同時，將背景噪音與殘響衰減 40dB，顯著提升下游語音辨識系統 20% 的辨識成功率。  
> **💡 核心觀念**：從含雜訊的複雜環境音中，精準提取出純淨的人聲（語音信號）。這在語音辨識（ASR）的前處理中，是決定辨識率成敗的關鍵第一步。  
> 👉 [🌐 更多資源](https://www.twman.org/AI/ASR/SpeechEnhancement) | [🤗 線上 DEMO 體驗 (Meta Denoiser)](https://huggingface.co/spaces/DeepLearning101/Speech-Quality-Inspection_Meta-Denoiser)

### 1. 前沿開源去噪模型與框架
* **[ClearVoice](https://github.com/modelscope/ClearerVoice-Studio)** `[2024-12-07]` 🔥
  * **核心優勢**：整合了語音增強與多人語者分離技術，能有效對付極度棘手的**雞尾酒會效應（Cocktail Party Effect）**。
  * **推薦場景**：多人視訊會議紀錄的聲軌拆分、吵雜戶外採訪音檔的極限人聲修復與提取。[🤗 官方 Demo](https://huggingface.co/spaces/alibabasglab/ClearVoice) | [📝 中文原理解讀](https://zhuanlan.zhihu.com/p/18109659892)
* **[Meta Denoiser](https://github.com/facebookresearch/denoiser)**
  * **核心優勢**：Facebook AI Research (FAIR) 推出的即時語音增強開山之作，奠定了深度學習在即時降噪領域的基礎。[📄 AlphaXiv 論文](https://www.alphaxiv.org/abs/2006.12847v3)

---

<details>
<summary><b>🗓️ 2020/08-2021/01 開發心得：從圖靈獎大神的貼文，到壓榨極致的 9MB 模型</b></summary>
<br>
分組投入約 150 天。說到為什麼會跳下來做語音增強 (去噪音)，這一切真的只是因為在 Facebook 上看到了那一面之緣的<b>圖靈獎大神（Turing Award）發文介紹 FAIR 的最新成果</b>，腦洞大開就跟著跳坑了！

<blockquote>
  <b>🧠 底層邏輯與技術差異</b><br>
  其實，噪音去除跟「聲音分離 (Source Separation)」可以做聯想，兩者的基本概念差不多。差別在於：噪音去除是純粹把「非人聲」的頻段或特徵給過濾掉（實作時記得要注意音檔是否為多通道 Multi-channel）。
</blockquote>

<blockquote>
  <b>🧪 數據「煉丹」的眉角：算力與語系的拉扯</b><br>
  做這個項目時，我們一樣彙整了相當多的學術論文和實驗結果。深度學習都是數據為王，但「去噪」任務的數據集相對好處理很多！因為網路上到處都能找到乾淨的語音跟純噪音，只要寫程式進行動態的調整與合併（Mix），就可以無限生成數量龐大的訓練數據集。<br><br>
  <b>這時你唯一需要考量的有兩點：</b><br>
  1. 你的 GPU 記憶體（VRAM）夠不夠大，能不能把這些海量音頻特徵整個吃下來？<br>
  2. 你的乾淨人聲數據集是不是「全英文」？如果你想要擁有極佳的「中文」去噪效果，在混合數據時就必須加入大量在地的中文語料。
</blockquote>

<blockquote>
  <b>🚀 實戰成果與效能突破</b><br>
  經過無數次的架構修剪與調參，順道一提，我們最終煉出來的模型大小，是經過極致優化的 <b>9 MB</b>！而且實時比 (RTF, Real Time Factor) 高達 <b>0.08</b>。這意味著在極低的硬體資源下，也能實現極速的即時語音降噪！
</blockquote>

</details>

### 🎧 音訊超解析與音質提升 (Audio Super-Resolution & Enhancement)

* **[NovaSR](https://github.com/ysharma3501/NovaSR)** `[2026-04-18]` 🔥
  * **核心優勢**：**打破大模型算力迷思的 TinyML 奇蹟！僅 52KB 的微型音訊超解析 (Super-Resolution) 模型**。能透過預測並補全高頻段，將 16kHz 的「電話級」沉悶音質，瞬間升頻為 48kHz 的高保真 (Hi-Fi) 全頻帶音訊。在 A100 上高達 3600 倍實時處理速度，即使在手機 CPU 上運行也幾乎零延遲。
  * **解決痛點 / 推薦場景**：**完美解決傳統音訊增強模型動輒數百 MB，無法在邊緣設備離線運行的致命痛點**。極度輕量的體積使其能無縫嵌入 TWS 無線藍牙耳機晶片、手機 NPU 或微控制器 (MCU)。是打造 **VoIP 網路通話即時增強**、**千路直播語音端側優化**，以及 **TTS (文字轉語音) 輸出高音質後處理** 的工業級黑科技。
  * **資源**：[🐙 GitHub](https://github.com/ysharma3501/NovaSR) | [🤗 線上 DEMO 與權重](https://huggingface.co/spaces/YatharthS/NovaSR)

---

## Speaker-Separation
**👥 Speaker Separation (中文語者分離)**

> **多語者分離技術解決了「雞尾酒會問題」的商業應用瓶頸。** 透過時域音訊分離網路 (TasNet)，即使在 3 人重疊說話的情境下，信號干擾比 (SIR) 改善量可達 15dB，讓會議記錄自動化轉寫準確率突破 90%。  
> **💡 核心觀念**：從混疊的聲音訊號中提取出單一目標使用者的聲音。這是為了解決經典的**「雞尾酒會問題 (Cocktail Party Effect)」**，即在多人同時說話的吵雜場景中，精準分離出每個人獨立的聲軌。  
> 👉 [🌐 更多資源](https://www.twman.org/AI/ASR/SpeechSeparation) | [🤗 HF Space Demo 體驗](https://huggingface.co/spaces/DeepLearning101/Speech-Separation)


### 1. 實戰模型與應用工具 (Practical Tools)
* **[ClearVoice](https://github.com/modelscope/ClearerVoice-Studio)** `[2024-12-07]` 🔥
  * **核心優勢**：阿里開源的「一站式」語音處理大作。不僅做降噪，還能做極限的多人分離與特徵提取。[🤗 線上 Demo](https://huggingface.co/spaces/alibabasglab/ClearVoice) | [📝 中文解讀](https://juejin.cn/post/7445237715863093275)
* **[SoloSpeech](https://github.com/WangHelin1997/SoloSpeech)** `[2025-06-03]`
  * **核心優勢**：一鍵提取指定說話者的音訊，大幅提升人聲清晰度。[📝 中文解讀](https://zhuanlan.zhihu.com/p/1913305854289097038)
* **[TOLD (ICASSP 2023)](https://zhuanlan.zhihu.com/p/650346578)**：能對混疊語音直接建模的說話人日誌 (Speaker Diarization) 框架。
* **[Mossformer (ICASSP 2023)](https://zhuanlan.zhihu.com/p/609728122)**：效能極佳的單聲道語音分離模型。

### 2. 經典論文與底層架構 (Classic Papers & Architectures)
了解語音分離的底層演進，以下是必讀的學術基石：
* **[Stabilizing Label Assignment for Speech Separation](https://github.com/SungFeng-Huang/SSL-pretraining-separation)**：基於自監督預訓練 (Self-supervised Pre-training) 的分離框架。[📄 arXiv:2010.15366](https://arxiv.org/abs/2010.15366)
* **[Sudo rm -rf](https://github.com/etzinis/sudo_rm_rf)**：高效的通用音訊源分離網路。[📄 arXiv:2007.06833](https://arxiv.org/abs/2007.06833) | [🐙 Asteroid 實作](https://github.com/asteroid-team/asteroid/blob/master/asteroid/models/sudormrf.py)
* **[Dual-Path Transformer (DPTNet)](https://arxiv.org/pdf/2007.13975v3.pdf)**：直接對上下文感知的端對端單聲道語音分離。
* **[Dual-path RNN (DPRNN)](https://github.com/JusperLee/Dual-path-RNN-Pytorch)**：用於時域分離的高效長序列建模。[📄 arXiv:1910.06379](https://arxiv.org/pdf/1910.06379.pdf) | [📝 閱讀筆記](https://zhuanlan.zhihu.com/p/104606356)

---

<details>
<summary><b>🗓️ 2020/08-2021/01 開發心得：破解雞尾酒會問題的資料煉丹術</b></summary>
<br>
投入約 150 天。如同做語音常踩的坑，比較常碰到的是在做網路架構參數調整時「導致 loss 壞掉」等等問題。反而因為數據集造成的問題少很多，網路上很容易找到各種資料，比賽也多，有各種模型架構的結果可以參考（當然，多數一樣是英文數據）。

<blockquote>
  <b>🚧 語音數據合成的藝術：完全重疊 vs 部分重疊</b><br>
  語音坑最棒的地方在於，只要有了像 <code>aishell</code> 等乾淨的數據集，你想要切割或合併成「混合語音」都不是太大的問題！<br><br>
  這裡做數據相對簡單一點：我們直接把數據集打散混合，隨機挑選兩個人，然後分別挑出語音做混合 (Mix)。<b>如果長度不同，就選擇短者為參考，將長者切到與短者相同。</b><br><br>
  但要注意的是，<b>「兩兩完全重疊」與「兩兩互不完全重疊」對模型效果有不小的影響</b>！我們第一波產出的數據是兩兩完全重疊的，後來為了解決不完全重疊的現實場景，又額外產出了第二波升級版數據。
</blockquote>

<blockquote>
  <b>📊 實戰數據配方大公開</b>
  <ul>
    <li><b>第一版 (完全重疊)</b>：Train 約 5 萬多筆 (32小時) / Val 約 1 萬多筆 (10小時) / Test 約 9 千多筆 (6小時)。</li>
    <li><b>第二版 (互不完全重疊)</b>：Train 約 9 萬多筆 (112小時) / Val 約 2 萬多筆 (26.3小時) / Test 約 2 萬多筆 (29.4小時)。</li>
  </ul>
</blockquote>

<blockquote>
  <b>🧠 追隨大神腳步與架構大亂鬥</b><br>
  中間意外發現了 Google Brain 的 <code>wavesplit</code>，在有噪音及兩人同時講話情形下感覺效果不差，但沒找到相關 code，未能進一步驗證。<br><br>
  而且，又是那位有一起用餐之緣的深度學習大神 <b>Yann LeCun</b>！繼發文介紹完去噪後，又發文介紹了語音分離。後來我們陸續研究了各種架構，包含把 NLP 最早應用的 Transformer 導入的 <code>DPT-NET (Dual-path transformer)</code>、<code>DP-RNN</code>，還有 <code>VoiceFilter</code>、<code>TasNet</code>、<code>Conv-TasNet</code> 跟 <code>sudo-rm-rf</code> 等等。
</blockquote>

<blockquote>
  <b>🎓 台大李宏毅老師的指點與 CPU 落地的最後一哩路</b><br>
  這段旅程絕對不能錯過台大電機李宏毅老師的 <code>SSL-pretraining-separation</code> 論文（務必去看李老師的影片！）。最後也是多虧李老師及第一作者黃同學的解惑，小夥伴們才又更深入地確認並且解決問題。<br><br>
  在工程端，我們也深入研究了 <code>Data Parallel</code> 跟 <code>Distributed Data Parallel (DDP)</code> 的差異。但說到底，<b>如何才能在 CPU 上跑得又快又準，才是這個專案真正能落地的關鍵！</b>
</blockquote>

</details>

---

## Speech-Synthesis
**🗣️ Chinese Speech Synthesis & TTS (中文語音合成與音色克隆)**

> **零樣本 (Zero-shot) 聲音克隆將客製化語音成本降至極限。** 最新的開源 TTS 模型僅需提供 3 到 5 秒的乾淨參考音檔，即可生成自然度 (MOS 分數) 超過 4.2 的合成語音，將配音成本縮減 95% 以上。

*「想做有聲書、全自動短影音，還是專屬的虛擬 VTuber 聲優？目前的 TTS 技術不僅告別了傳統的『機器人平淡嗓音』，還能做到 3 秒極速複製你的聲音。本清單為你拆解目前最主流的歐美大廠方案與亞洲霸榜神作，讓你根據資安需求與硬體條件精準選型。」*

### 💡 效能指標：如何評估一個 TTS 模型的好壞？
* **Zero-Shot Cloning (零樣本克隆)**：模型不需要重新訓練 (Fine-tuning)，只需聽你講 3~10 秒的聲音，就能直接用你的音色唸出新稿子。
* **Latency (延遲)**：對於即時對話的 AI Agent，生成聲音的延遲至關重要。像 Orpheus TTS 標榜的 25ms 延遲，就是針對即時互動場景設計的。
* **Prosody (韻律感)**：聲音像不像真人，關鍵在於模型能否根據上下文自動加入呼吸聲、停頓和重音。

---

### 1. 歐美 AI 巨頭與國際開源社群 (資安友善 / 輕量部署篇)
如果你對專案的「原產地」有嚴格要求，或者伺服器沒有配備頂級 GPU，以下由歐美巨頭或國際社群主導的專案是你的首選：

| 模型/工具名稱 | 開發團隊/生態 | 💡 核心優勢與解決痛點 | 🚀 推薦場景與資源 |
| :--- | :--- | :--- | :--- |
| **Voxtral TTS (4B)** | 🇫🇷 **Mistral AI** `[2026-03-27]` | **34 億參數跑在手機上**。生成速度是真人說話的 6 倍，延遲 < 0.1 秒。權重全開源 MIT 協議！支援英、法、德等 9 語系 (暫無中文)。 | 筆電端本地部署、多語系<br>`[極低延遲]`<br>[🤗 Model](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) |
| **OpenAI Edge TTS** | 🇺🇸 **微軟/OpenAI 生態** | **完全免算力、免費白嫖！** 透過呼叫微軟 Edge 瀏覽器的語音介面，免 GPU 就能產出高水準語音。 | 輕量網頁應用、零成本<br>`[免 GPU]`<br>[🐙 GitHub](https://github.com/travisvn/openai-edge-tts) |
| **Parler-TTS** | 🇺🇸/🇪🇺 **Hugging Face** `[2024-09]` | **安裝最無腦的輕量之王**。HF 官方開源，主打「一行指令安裝」，對開發者極度友善。 | PoC 開發、英/歐語系<br>`[極易部署]`<br>[🐙 GitHub](https://github.com/huggingface/parler-tts) |
| **Kokoro-TTS** | 🌐 **國際開源社群** `[2024-11]` | **歐美社群熱推平替**。架構輕量且聲音自然，是取代龐大模型的優質選擇。 | 本地輕量語音助理<br>`[社群熱推]`<br>[🌐 官方介紹](https://kokorotts.net/zh-Hant) |
| **VALL-E X / DragonV2.1** | 🇺🇸 **Microsoft (微軟)** `[2025-07 更新]` | **跨語言音色保留**。微軟的經典架構與最新模型，技術底蘊深厚。 | 企業多語種配音<br>`[大廠背書]`<br>[📝 VALL-E 教學](https://mp.weixin.qq.com/s/Fo8ESzbEfjZQNUUx_giJRA) |
| **Orpheus TTS** | 🌐 **開源社群** `[2025-03]` | **即時對話王者**。25ms 超低延遲，專為即時雙向對話設計。 | 語音 AI Agent<br>`[超低延遲]`<br>[🐙 GitHub](https://github.com/canopyai/Orpheus-TTS) |
| **NeuTTS Air** | 🌐 **開源社群** `[2025-10]` | **主打端側運算 (On-Device)**。極小體積與超低功耗，可直接部署於 iOS/Android。 | 離線隱私保護 APP<br>`[端側部署]`<br>[🐙 GitHub](https://github.com/neuphonic/neutts-air) |

---

### 2. 亞洲/中國開源霸榜神作 (極致擬真 & 零樣本克隆篇)
*技術客觀評析：在「中文」表現上，以下模型目前領先全球。它們不僅精確掌握中文發音，甚至能生成帶有「笑聲、嘆氣、語氣詞」的超擬真語音。（註：注重地緣資安的專案，建議於完全離線的沙盒環境中運行）*

| 模型名稱 | 開發團隊 | 💡 核心優勢與突破點 | 🚀 推薦場景與資源 |
| :--- | :--- | :--- | :--- |
| **GPT-SoVITS** | 🇨🇳 **RVC-Boss** | **人聲克隆無冕王！** 只要 1 分鐘語音樣本就能完美複製聲音，GitHub 狂攬 35k+ Stars。 | VTuber 聲優、有聲書<br>`[霸榜神作]`<br>[🐙 GitHub](https://github.com/RVC-Boss/GPT-SoVITS) |
| **ChatTTS** | 🇨🇳 **2noise** `[2024-06]` | **打破 AI 機械音的終極武器**。支援在語句中加入「笑聲」、「停頓」，擬真度極高。 | AI Podcast、劇情對白<br>`[情緒控制]`<br>[🐙 GitHub](https://github.com/2noise/ChatTTS) |
| **Qwen3-TTS** | 🇨🇳 **阿里巴巴** `[2025-12]` | **不只克隆，還能「捏聲音」**。提供 VoiceDesign (音色創造) 與 VoiceClone (音色克隆)。 | 遊戲 NPC 配音<br>`[音色創造]`<br>[📝 中文解讀](https://zhuanlan.zhihu.com/p/1987225312841445557) |
| **Fun-CosyVoice3** | 🇨🇳 **阿里通義百聆** `[2025-12]` | **極速克隆專家**。只需短短 3 秒錄音，就能複製並轉換成 9 種不同的語言。 | 出海行銷影片翻譯<br>`[3秒克隆]`<br>[🐙 GitHub](https://github.com/FunAudioLLM/CosyVoice) |
| **MOSS-TTSD / F5-TTS** | 🇨🇳 **復旦 / 上海交大** `[2025-07]` | **學術界頂規猛獸**。MOSS 經百萬小時訓練；F5-TTS 15 秒樣本完成克隆。 | 底層架構二次開發<br>`[巨量訓練]`<br>[🌐 MOSS Project](https://www.open-moss.com/en/moss-ttsd/) |

* **[Luna-TTS](https://vuilabs-ai.github.io/luna-tts)** `[2026-08]` 🔥 `[擴散語言模型]` `[全並行TTS]` `[首包延遲41.6ms]` `[Seed-TTS-Eval四冠王]` `[塊因果流式]`
  * **核心優勢**：**打破自迴歸「逐字念」串行解碼的結構性代價，VUI Labs 推出首個以 1M 小時預訓練從理論走進工程實戰的擴散語言模型（dLLM）語音合成家族！** 論文（arXiv:2608.11593）採用「Luna-Codec（25Hz/8層RVQ、WavLM語義錨定）+ 共享 0.6B 擴散骨幹」架構，創新開創兩大檔位：全並行版本採 Absorbing-state 離散遮罩擴散（32 步迭代去噪），原生具備零樣本音色克隆與語音編輯能力，並由獨立雙向 Qwen3-0.6B 模組連續調節語速；Realtime 流式版本在 1.28 秒（32 幀）邊界引入塊因果機制（塊間 AR、塊內並行去噪），在 H20 雙卡並行 CFG 下**首包延遲僅 41.6ms**（一段 10.6 秒語音 254ms 出完，RTF 0.0240）。系統更首創「漸進適應三步曲（預訓練 Qwen3 文本 LLM ➔ 換雙向注意力與擴散目標 ➔ 塊因果微調）」白撿多語言先驗，搭配軌跡級 GRPO 強化學習將詞錯率與音色相似度轉為梯度優化。在 Seed-TTS-Eval 評測中以 0.6B 參數量於中文 CER (0.73)、英文 WER (1.49)、中文 SIM (79.7) 與英文 SIM (76.8) **四項指標全面奪下第一**！
  * **解決痛點 / 推薦場景**：完美解決了傳統自迴歸（AR）TTS「解碼串行隨時長線性膨脹、一步採樣錯誤即向後傳染引發漏字重複、以及強行對 RVQ 二維網格硬編序」的三大骨灰級代價。 克服了以往擴散 TTS 僅限專用小模型或事後魔改缺乏流式能力的瓶頸。極度適合**打造超低延遲且支援隨時打斷的全雙工即時語音對話 Agent**、**精細化情緒控制與非語言發聲（笑聲/嘆氣）的沉浸式有聲書/播客產線**，以及**需要高質量零樣本音色克隆與局部語音無痕編輯的影視後期管線**。
  * **資源**：[🌙 官方專案主頁 (含試聽)](https://vuilabs-ai.github.io/luna-tts) | [📄 arXiv 技術報告 (2608.11593)](https://arxiv.org/abs/2608.11593)

---

### 🔥 2025-2026 前沿創新與特殊場景模型 (Special Cases)

<a id="upd-lyria-4"></a>
* **[Lyria 4 (Google DeepMind 音樂生成模型，先產帶時間戳歌曲計畫再生成，支援段落與音軌編輯)](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/lyria-4/)** `[2026-12-16]` `[音樂生成]` `[多模態]` `[局部編輯]` `[SynthID]`
  * **核心優勢**：**Google DeepMind 於台北時間 12 月 16 日凌晨發布 Lyria 4，先產出帶時間戳的歌曲計畫 (段落、BPM、編曲、歌詞) 再生成 45 秒至 5 分鐘、48 kHz 的音樂，可吃使用者自己的錄音作參考 (哼唱、吉他 riff、鼓 loop、人聲)。**支援段落編輯、音軌 (stem) 編輯、換曲風，以及保留音色與旋律的歌詞翻譯；已上 Google Flow Music、Gemini API 與 AI Studio，Gemini app 先給 Google AI Ultra 訂戶預覽，YouTube Dream Track 逐步推出，產出帶 SynthID 浮水印。
  * **解決痛點 / 推薦場景**：**解決了「AI 音樂只能整首重抽，改一句歌詞、換一段副歌就要從頭再來」的痛點。**舊方法：一次生成定生死，不滿意就重新生成整首。甜點區：廣告與短影音配樂、遊戲與直播即時音樂、需要反覆修改段落與音軌的創作流程。
  * **量化基準**：官方未公布參數、架構與任何量化基準，本則無可引用的評測數字，僅有功能規格。
  * **資源**：[Google 官方部落格 (2026-12-15，台北 12-16 凌晨)](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/lyria-4/)
  * **查證狀態**：閉源 API 模型，無權重釋出；功能與推出範圍皆為官方公布，生成品質與版權過濾機制尚未見獨立評測。商用授權條款以各產品介面所載為準。

* **[AnyEdit (免分離語音／歌聲局部編輯)](https://arxiv.org/abs/2610.15665)** `[2026-10]` 🔥 `[語音編輯]` `[歌聲編輯]` `[免聲源分離]` `[Flow Matching]` `[DPO]`
  * **核心優勢**：**不用拆人聲，嘈雜錄音直接局部改詞：改對內容、保住音色、背景一點不動。** 兩階段解耦設計：先用指令引導的自回歸編輯器在「乾淨空間」改語義（噪聲魯棒韻律 tokenizer 以師生蒸餾，從帶噪錄音還原乾淨韻律 token），再用 Flow Matching 聲學渲染把編輯結果貼回原始聲場，噪音、混響、伴奏自然繼承。另有「未修改區感知監督」守住沒改的片段不漂移，並從流行歌重複段落挖出真人對真人的歌唱編輯對做 DPO 後訓練，不靠合成歌聲。
  * **解決痛點 / 推薦場景**：**過去改真實錄音只能二選一：端到端改會把內容和環境攪在一起、背景崩壞；先分離再編輯，分離本身就傷音質、唱歌伴奏更拆不乾淨。** AnyEdit 全程跳過聲源分離，在自建 AnyEditBench（中英雙語，乾淨／模擬加噪／真實野外三種條件）上，內容準確度、主觀品質、背景一致性全面勝過基線。極度適合**播客口誤修正**、**改歌詞不重錄**、**短影音 UGC 二創**。⚠️ 需約 10 秒上下文才能還原完整環境、不支援即時編輯；能篡改人聲內容，部署時要搭配偽造檢測與浮水印。
  * **資源**：[📄 論文 (arXiv:2610.15665)](https://arxiv.org/abs/2610.15665) | [🌐 專案主頁與 Demo](https://any-edit.github.io/)

* **[Supertonic v3](https://github.com/supertone-inc/supertonic)** `[2026-09]` 🔥 `[99M極致輕量]` `[純CPU推論]` `[本地隱私]` `[ONNX/WebGPU]`
  * **核心優勢**：**打破 TTS 對 GPU 的算力壟斷，僅 99M 參數即可在瀏覽器與純 CPU 環境極速狂飆的語音引擎！** 韓國 NAVER 旗下團隊重磅開源，採用前沿的 Flow Matching 與 ConvNeXt 架構，直接跳過傳統梅爾頻譜層。體積僅為同類開源模型的 1/20，更新增 LARoPE 與 SPF 技術徹底消滅漏字與重複讀音。其內建的「複雜文本正規化」黑科技，能精準唸出帶有小數點的金錢、電話分機與特殊縮寫，實測準確率強勢輾壓 OpenAI TTS 與 ElevenLabs。
  * **解決痛點 / 推薦場景**：**完美解決傳統開源大模型 TTS「部署笨重、吃顯存」，以及雲端 API「網路延遲高、商業機密與隱私易外洩」的雙重致命痛點。** 支援 31 種語言，ONNX 模型僅約 350MB，甚至在樹莓派或電子書閱讀器上都能實現 0.3x RTF 的超越實時生成。極度適合部署於**無 GPU 的邊緣運算設備 (Edge AI)**、**極重視隱私的醫療/金融本地端朗讀系統**，以及開發**瀏覽器端零延遲 WebAI 語音助理**。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/supertone-inc/supertonic) | [🤗 HuggingFace 權重 (v3)](https://huggingface.co/Supertone/supertonic-3) | [📄 基礎架構論文 (arXiv:2503.23108)](https://arxiv.org/abs/2503.23108) | [📄 LARoPE 對齊論文](https://arxiv.org/abs/2509.11084) | [📄 SPF 訓練論文](https://arxiv.org/abs/2509.19091)

* **[X2Streaming-TTS (X Square Robot)](https://arxiv.org/abs/2608.18661)** `[2026-08]` 🔥 `[真流式TTS]` `[逐token合成]` `[嚴格因果]` `[低延遲對話]` `[Qwen3-TTS]`
  * **核心優勢**：**真流式，不是攢夠一句再開工：文本 token 一到就出聲，首包延遲中位數僅 15.8 毫秒。** X Square Robot 開源，建在 Qwen3-TTS 之上、嚴格因果零前瞻。核心武器「因果承諾」：發音不確定的片段先掛起（「3」後面接 laps 讀 three、接 rd 讀 third），等後續 token 到達、發音確定才原子性釋出，一經播出永不修訂；再用容量自適應、標點感知的切分管住 KV cache 預算（利用率 76.93%、被迫硬切僅 0.54%）。第二招「語音狀態繼承」：Code2Wav 完整狀態跨段傳遞、Talker 只帶最近幾步歷史，段間邊界不連續度 0.1092（競品 0.1915）、說話人相似度 0.9511，拼接感近乎消失。品質與離線基線同級（最大退化 0.62 個百分點），128 路併發 TTFT 也才 260.8 毫秒。
  * **解決痛點 / 推薦場景**：**市面「流式 TTS」多半是偽流式：等句界、切小段，本質還是在等；一等，對話的人味就沒了。** 更深的難題是資訊不完備下做不可逆決策：先讀錯了，播出去的聲音收不回來。X2Streaming-TTS 證明逐 token 消費不必犧牲正確率，連數字單位符號這類歧義重災區，完整正確讀法率 73.3%（最強競品 40%）。極度適合**即時語音對話系統**、**LLM 語音助手接話**、**即時翻譯播報**。⚠️ 能力上限綁 Qwen3-TTS 骨幹；僅評測中英兩語；Talker 歷史長度是固定超參數，未隨場景自適應。
  * **資源**：[📄 論文 (arXiv:2608.18661)](https://arxiv.org/abs/2608.18661) | [🐙 GitHub](https://github.com/X-Square-Robot/X2Streaming-TTS)

* **[X-Voice (30語系零樣本跨語言語音克隆)](https://arxiv.org/abs/2605.05611)** `[2026-05]` 🔥
  * **核心優勢**：**首創「免文字稿 (Transcript-free)」的非自回歸語音克隆黑科技，僅 0.4B 參數即完美實現 30 國語言零樣本聲音複製且「零口音外洩」！** 基於 Flow Matching 與自蒸餾的兩階段訓練範式，徹底拔除了傳統 TTS 依賴參考音檔文字稿的限制。透過獨創的「雙層語言注入」與 FiLM 特徵動態調制，精準分離說話人音色與目標語言發音，在 RTX 4090 上達成 RTF 0.073 的極速推論，效能強勢輾壓數十億參數的自回歸巨獸。
  * **解決痛點 / 推薦場景**：**完美解決了傳統客製化語音在真實自然口語中「缺乏精準逐字稿」，以及跨語言合成時產生「濃厚外國口音 (Accent Leakage)」的致命痛點。** 無需漫長的微調煉丹，只需幾秒鐘的參考音訊即可直接上陣。極度推薦用於打造**影視多語言在地化無縫配音**、**無文字系統的方言保存**，以及部署於算力極限**邊緣運算設備的多語系 AI 虛擬助理**，是高質量低延遲克隆的工業級開源首選。
  * **資源**：[🐙 GitHub 官方源碼](https://github.com/sunnyxrxrx/X-Voice) | [📄 論文](https://arxiv.org/abs/2605.05611) | [🤗 HF 模型權重](https://huggingface.co/XRXRX/X-Voice/tree/main) | [🌐 線上 Demo 體驗](https://sunnyxrxrx.github.io/X-Voice-Demo/)
  <br>`[零樣本語音克隆]` `[跨語言無口音]` `[免文字稿]` `[極低延遲]`

* **[MOSS-TTS-Nano (OpenMOSS)](https://github.com/OpenMOSS/MOSS-TTS-Nano)** `[2026-04]` 🔥 `[0.1B極輕量]` `[單核CPU]` `[ONNX推理]` `[48kHz雙聲道]` `[零樣本克隆]`
  * **核心優勢**：**把模型做小才是真功夫：總參數僅 0.1B，卻原生輸出 48kHz 雙聲道，還能在單核 CPU 上流式跑零樣本聲音克隆。** 復旦 NLP 實驗室與 OpenMOSS 團隊開源（Apache 2.0），關鍵在自研 Cat 音訊 tokenizer：純因果 Transformer、僅 20M 參數，把 48kHz 雙聲道壓到 12.5Hz token 流（16 層 RVQ、0.125–2 kbps 可變碼率），自回歸步數大減，0.1B 主模型才跑得動。推理走 ONNX 管線徹底脫離 PyTorch，官方實測 MacBook Air M4 單核流暢、效率約為原版 2 倍；支援 20 語（含中英日韓），長文本自動分段克隆防音色漂移。
  * **解決痛點 / 推薦場景**：**端側 TTS 的老兩難：VITS/Piper 輕但只有 22kHz 單聲道機械音，ChatTTS/CosyVoice 好聽但吃 GPU 顯存、還要拖幾 GB 的 PyTorch 環境。** MOSS-TTS-Nano 用架構裁剪同時拿下音質規格與部署親和：ONNX 權重可直嵌 Python/C++/Rust/Android，另有瀏覽器朗讀擴充與 vLLM-Omni 服務端點。極度適合**車載系統**、**離線朗讀插件**、**嵌入式 AI 硬體**、**即時語音 Agent**。⚠️ 落地第一坑：pynini/WeTextProcessing 裝不上，先用 conda 裝預編譯版再裝其餘依賴；預設強制 CPU provider，上 GPU 要換 onnxruntime-gpu 並顯式指定 cuda。
  * **資源**：[🐙 GitHub](https://github.com/OpenMOSS/MOSS-TTS-Nano) | [🤗 ONNX 權重](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX) | [📄 MOSS-TTS 技術報告 (arXiv:2603.18090)](https://arxiv.org/abs/2603.18090) | [📄 Tokenizer 論文 (arXiv:2602.10934)](https://arxiv.org/abs/2602.10934)

* **[Supertonic 3](https://github.com/supertone-inc/supertonic)** `[2026-04-29]` 🔥
  * **核心優勢**：**終結雲端 API 依賴的邊緣運算霸主，僅約 99M 參數在純 CPU 上最高實現 0.006× 實時因子的極速 TTS！** 徹底脫離 PyTorch 執行時，完全基於模組化 ONNX 流水線運行，無需 GPU 即可在本地端實現支援 31 種語言的端到端語音合成。結合專屬 Voice Builder 工具，還能從真實樣本提取風格向量（JSON），達成永久本地所有權的個人化語音克隆。
  * **解決痛點 / 推薦場景**：**完美解決了傳統商業語音 API「延遲高、按字計費成本昂貴」以及「機密資料上傳雲端有隱私外洩風險」的致命痛點**。極致輕量的架構與跨平台原生支援（包含 Python、Node.js、Rust 等），讓它甚至能在 Raspberry Pi 或電子書閱讀器（飛行模式）上離線流暢運作。極度適合用於**內容創作者無限制批量生成多語言影片配音**、要求絕對隱私的**企業級本地語音播報系統**，以及**無網環境的邊緣運算設備 (Edge AI)**。
  * **資源**：[🐙 GitHub](https://github.com/supertone-inc/supertonic)
  `[本地部署]` `[純CPU推論]` `[極低延遲]` `[隱私優先]`

* **[MAGIC-TTS](https://yongaifadian1.github.io/MAGIC-TTS/)** `[2026-04-23]` 🔥
  * **核心優勢**：**首創「毫秒級」Token 級局部時長與停頓顯式控制系統，賦予 AI 語音「導戲級」的節奏感**。華南理工大學團隊力作，打破了現代 TTS 模型僅能全局調速的「黑盒」限制。透過雙重時間建模與零值校正技術，開發者能精確指定每一個字的發音長度（如將「左」拉長 100ms）以及任意位置的停頓時長（如驗證碼中間精準停頓 260ms），且完全不影響整句的自然度。
  * **解決痛點 / 推薦場景**：**徹底解決了傳統 TTS 在「高辨識需求」場景下語速失控或節奏不明的痛點。** 完美適配於**驗證碼/訂單號播報**（分組強調）、**車載導航指令**（轉向關鍵詞重音）、**語言教學與糾錯**（精確控制讀音細節）以及**戲劇化台詞生成**。它是目前市場上少數能同時滿足「聽得自然」與「說得精準」的工業級精細化控制方案。
  * **資源**：[🐙 GitHub](https://github.com/yongaifadian1/MAGIC-TTS/) | [🤗 HuggingFace 權重](https://huggingface.co/maimai11/MAGIC-TTS) | [🌐 官方線上 Demo](https://yongaifadian1.github.io/MAGIC-TTS/)

* **[Fish Audio S2-Pro](https://github.com/fishaudio/fish-speech)** `[2026-03-09]` 🔥
  * **核心優勢**：**全面超越閉源系統的 TTS 新霸主，首創「自然語言內聯控制」與 Dual-AR 架構！** 這款完全開源的模型（提供權重、訓練代碼與 SGLang 推論引擎）在中英文基準測試（如 Seed-TTS Eval）中，字錯誤率（WER）強勢擊敗了 Qwen3-TTS 與 Seed-TTS 等強敵。其最大突破是支援超過 15,000 種自然語言標籤（如 `[whisper in small voice]` 或 `[professional broadcast tone]`），讓開發者無需死記固定代碼，就能精準控制情感、語氣與節奏。
  * **解決痛點 / 推薦場景**：**解決了傳統高保真 TTS 模型推論極慢、以及多說話人場景切換困難的致命痛點。** 透過 4B 慢速 AR 與 400M 快速 AR 的雙軌架構，搭配 GRPO 強化學習與 SGLang 引擎優化，單張 H200 即可達成 0.195 的極低即時因子（RTF）與約 100ms 的首音頻延遲。極度適合打造 10~30 秒極速零樣本音色克隆、單次生成多說話人的沈浸式廣播劇，以及高併發的即時多輪對話智能體。
  * **資源**：[🐙 GitHub](https://github.com/fishaudio/fish-speech) | [🤗 HuggingFace 權重](https://huggingface.co/fishaudio/s2-pro) | [🌐 官方網站](https://fish.audio/) | [📄 技術報告與部落格](https://fish.audio/blog/fish-audio-open-sources-s2/)

  <details>
  <summary><b>📊 核心實測對標數據 & 💻 生產環境部署指南 (點擊展開)</b></summary>

  #### 🏆 基準測試壓制性表現
  * **Seed-TTS Eval 中文 WER**：0.54%（所有對比模型中最低，優於 MiniMax Speech-02 的 0.99% 與 Qwen3-TTS 的 0.77%）。
  * **Seed-TTS Eval 英文 WER**：0.99%（所有對比模型中最低，優於 Seed-TTS 的 2.25%）。
  * **Audio Turing Test**：得分高達 0.515（顯著超越 Seed-TTS 的 0.417）。
  * **EmergentTTS-Eval**：以 81.88% 取得最高得分。

  #### 🚀 SGLang 生產推論效能 (單張 H200 GPU)
  * **極致優化**：支援連續批次處理、分頁 KV 快取、CUDA 圖重放與 RadixAttention 前綴快取。
  * **高吞吐量**：突破 3,000+ tokens/s。
  * **自動快取 KV 狀態**：在聲音克隆場景中，同一聲音重複使用時前綴快取命中率平均達 86.4%（峰值 >90%），大幅降低算力開銷。

  #### 💻 開箱即用部署指令
  **環境安裝與 CLI 推論：**
  ```bash
  git clone [https://github.com/fishaudio/fish-speech.git](https://github.com/fishaudio/fish-speech.git)
  cd fish-speech
  pip install uv
  uv sync

  python -m fish_speech.text_to_speech \
  --text "你好，我是 Fish Audio S2-Pro" \
  --reference_audio reference.wav \
  --output output.wav
  Docker 極速部署：

  Bash
  docker pull fishaudio/fish-speech:latest
  docker run -it --gpus all fishaudio/fish-speech:latest
  (生產環境推薦搭配 SGLang 伺服器：sglang-omni)
  </details>


* **[Xiaomi Any2Speech](https://Any2Speech.github.io/)** `[2026-04]` 🔥
  * **核心優勢**：**定義「導戲級」控制力，首創 GST 分層協議實現長音頻情緒弧線。** 小米大模型團隊力作，將 TTS 從單句朗讀升級為「舞台級」演繹。透過 Global-Sentence-Token 三層架構與 CoT 思維鏈，能理解劇本邏輯並自動規劃長達 10 分鐘的情緒起伏、說話意圖與聲學場景，讓人聲、環境音與背景細節完美融合。
  * **解決痛點 / 推薦場景**：**徹底解決長篇音頻（如廣播劇、武俠評書）中角色狀態不連貫、環境音與人聲分離感重的「錄音棚感」。** 支援多角色複雜對白與長文自動轉譯。是打造沈浸式 AI 廣播劇、長篇播客自動生產、以及需要細膩情感遞進（如辯論、脫口秀）場景的工業級首選。
  * **資源**：[🌐 專案主頁](https://Any2Speech.github.io/) | [⚙️ OpenClaw 技能](https://clawhub.ai/whiteshirt0429/xiaomi-Xiaomi%20Any2Speech-beyondtts)

* **[Midasheng-audio-generate](https://nieeim.github.io/Dasheng-AudioGen-Web/)** `[2026-04]` ✨
  * **核心優勢**：**「一句話造世界」，首個全能型沈浸式全場景音頻生成框架。** 採用 Flow Matching 框架與 Midasheng Tokenizer，實現人聲、音樂、環境音的「一體化生成」。只需自然語言描述（如「雨中偵探獨白」），模型即可自動配置對應的混響、背景氛圍與情緒語音，無需任何後期拼接。
  * **解決痛點 / 推薦場景**：**解決了音訊後期製作中，人聲與環境音混響不匹配、音效素材尋找困難的痛點。** 支援細粒度分層控制與智能體（Agent）工作流。適合快速生成具備高度場景感的短影音配音、遊戲 NPC 環境語音，以及需要「聲畫同頻」的沈浸式內容創作。
  * **資源**：[🎵 Demo 頁面](https://nieeim.github.io/Dasheng-AudioGen-Web/) | [⚙️ OpenClaw 技能](https://clawhub.ai/jimbozhang/midasheng-audio-generate)

* **[Woosh](https://github.com/SonyResearch/Woosh)** `[持續更新]` 🔥
  * **核心優勢**：**索尼 (Sony Research) 釋出的超級大禮，工業級 AI 動態音效 (Foley) 生成神器！** 補足了生成式 AI 在「擬音與環境音效」領域的空白。承襲索尼影業與 PlayStation 的深厚聲學底蘊，它生成的音效不再是粗糙的白噪音拼接，而是具備極強空間感與物理真實感的高保真音頻 (如物體劃破空氣的呼嘯聲、魔法技能音效)。
  * **解決痛點 / 推薦場景**：**徹底解決短影音後期、獨立遊戲 (Indie Games) 開發與廣播劇製作時「找不到合適音效」與「高昂素材版權費」的致命痛點。** 帶動了音效製作從「素材庫檢索」到「按需客製化生成」的典範轉移。只要輸入文本提示 (Prompt，如「跑車飛馳而過」)，就能讓缺乏專業錄音棚的零預算小團隊，輕鬆量產源源不絕的 3A 級聲音素材。
  * **資源**：[🐙 GitHub](https://github.com/SonyResearch/Woosh) | [📦 第三方一鍵整合包 (免代碼版)](https://pan.quark.cn/s/8228a6fd7384?pwd=1QxE)

* **[OmniVoice](https://github.com/k2-fsa/OmniVoice)** `[2026-04-02]` 🔥
      * **核心優勢**：**0.8B 極小參數達成 600+ 語言覆蓋，TTS 從「拚規模」轉向「拚效率」的劃時代作。** 小米 AI 實驗室（Daniel Povey 團隊）出品，不僅支援 12 種中國方言（如四川話、東北話），更實現了「零樣本音色克隆」與「情緒同步」的雙重突破。其極致輕量的架構，讓開發者能以極低硬體負擔實現「真人口吻」的細膩表達。
      * **解決痛點 / 推薦場景**：**徹底解決傳統模型因體積龐大難以落地邊緣設備，以及中英混說、方言朗讀具備「機械感」的通病。** 支援耳語、ASMR 與細粒度情緒控制，完美契合「短影音在地化旁白」、「車載語音助理」與「跨國產品出海」等場景。它將聲音轉化為「可複用數位資產」，讓中小團隊也能低門檻打造具備品牌 IP 感的虛擬員工聲音。
      * **資源**：[🐙 GitHub](https://github.com/k2-fsa/OmniVoice) | [📄 論文：OmniVoice (arXiv)](https://www.google.com/search?q=https://arxiv.org/abs/2604.XXXXX) | [🌐 官方技術解讀](https://uy6npdpeoi.feishu.cn/docx/EAWYdWWO7ormNPxUhyVcO3GSnUc)

* **[ControlAudio](https://control-audio.github.io/Control-Audio)** `[2025-10]` 🔥 `[精確時間控制]` `[語音音效一體化]` `[漸進式擴散]`
  * **核心優勢**：**打破文生音訊的「時序與語意」黑盒，首創能精確控制聲音發生時間與清晰人聲台詞的統一擴散框架！** ControlAudio 透過獨創的「漸進式擴散建模與引導採樣」策略，解決了傳統 AI 音訊生成無法精準卡點的問題。它將文字、時間標註與音素（Phoneme）資訊統一編碼，讓生成過程「由粗到細」（先決定場景時間結構，再精雕人聲內容），其詞錯誤率（WER）低至驚人的 6.84%，幾乎逼近真實語音水準。
  * **解決痛點 / 推薦場景**：**完美解決了影視與短影音後期製作中「音效無法精準對齊畫面時間軸」與「人聲旁白與背景音混雜不清」的致命痛點。** 創作者無需再靠「盲測抽卡」來碰運氣，只需給予結構化指令（例如指定：2至5秒鳥叫，接著人聲說出特定台詞並伴隨雨聲），即可一次生成極具空間感與邏輯性的複合音軌。極度適合用於**自動化影視動態配音（Foley）**、**高沉浸感廣播劇/Podcast 生成**，以及需要聲畫精準同步的**遊戲場景與 NPC 語音構建**。
  * **資源**：[📄 論文](https://arxiv.org/abs/2510.08878) | [🌐 官方 Demo 與試聽](https://control-audio.github.io/Control-Audio)

- **2026-02-22 Ming-flash-omni-2.0**
  - **說明**：透過簡單指令即可控制產生音訊的語速、音量、音調。
  - **資源**：[🐙 GitHub](https://github.com/inclusionAI/Ming-omni-tts) | [🤗 HF Model](https://huggingface.co/inclusionAI/Ming-flash-omni-2.0) | [📝 公眾號解讀](https://mp.weixin.qq.com/s/x3DPVL92NhO4ENm6WId-uw)

- **2026-01-26 Chroma 1.0 (全雙工對話專用)**
  - **說明**：專為全雙工（Full-duplex）即時語音對話設計。150ms 超低延遲與隨時可打斷的特性，是開發虛擬陪伴或即時客服 Agent 的完美引擎。
  - **資源**：[🐙 GitHub](https://github.com/FlashLabs-AI-Corp/FlashLabs-Chroma) | [🤗 HF Model](https://huggingface.co/FlashLabs/Chroma-4B) | [📝 公眾號解讀](https://mp.weixin.qq.com/s/V9xctkJYAuoURqbREXHidQ)

* **[VoxCPM 2](https://github.com/OpenBMB/VoxCPM)** `[2026-04]` 🔥
  * **核心優勢**：**雲端聽覺藝術畫筆！OpenBMB 釋出的 2B 參數無分詞器 (Tokenizer-Free) 端到端 TTS 大模型。** 基於擴散自回歸架構，支援 30+ 語言與多種方言，能直接從 16kHz 參考音頻輸出 48kHz 高保真音訊。其「零樣本音色克隆」技術能精準模擬呼吸、語調等極致情緒細節。
  * **解決痛點 / 推薦場景**：**用算力換取擬真度上限，解決傳統 TTS 缺乏情感與自然度的痛點。** 配合 Nano-vLLM 引擎可在單張 RTX 4090 上實現低實時因子 (RTF)。是打造高階數位人/虛擬陪伴、有聲書與短影音情感配音，以及建構頂級雲端 TTS API 服務的最佳開源底座。
  * **資源**：[🐙 GitHub](https://github.com/OpenBMB/VoxCPM)
  - **[2025-12-12] VoxCPM 1.5**
    - **說明**：告別機械音的「最強嘴替」。
    - **資源**：[🤗 HuggingFace](https://huggingface.co/openbmb/VoxCPM1.5) | [📝 公眾號解讀](https://mp.weixin.qq.com/s/kmA6aZmCIhv1x0qS1kPCNg)

- **2025-08-15 ZipVoice (純 CPU 推理)**
  - **說明**：擺脫對昂貴 GPU 的依賴，純靠 CPU 就能實現流暢語音合成。預算有限或輕量雲端伺服器部署的絕佳方案。
  - **資源**：[🐙 GitHub](https://github.com/k2-fsa/ZipVoice)

- **2025-08-08 KittenTTS**
  - **說明**：超迷你 TTS 模型（< 25 MB）。[🐙 GitHub](https://github.com/KittenML/KittenTTS) | [📝 Reddit 討論](https://www.reddit.com/r/LocalLLaMA/comments/1mhyzp7/kitten_tts_sota_supertiny_tts_model_less_than_25/?tl=zh-hant)

- **2025-07-25 Higgs Audio V2**
  - **說明**：李沐團隊開源，支援越南語。[🐙 GitHub](https://github.com/boson-ai/higgs-audio) | [📝 李沐教學](https://zhuanlan.zhihu.com/p/1931365847840069074)

- **2025-07-23 FreeAudio**
  - **說明**：90秒長時可控音效生成 (如狼嚎、蟋蟀聲)。[🌐 Project](https://freeaudio.github.io/FreeAudio/)

- **2025-06-05 OpenAudio S1**
  - **說明**：高可控多語言 TTS。[🤗 HuggingFace](https://huggingface.co/fishaudio/openaudio-s1-mini)

- **2025-03-30 MegaTTS3**
  - **說明**：字節跳動開源 0.45B 中英雙語模型。[🤗 Demo](https://huggingface.co/spaces/ByteDance/MegaTTS3)

---

## Speech-Datasets
**💾 開源語音資料集 (Speech Datasets)**

*沒有百萬小時的煉丹爐，生不出好模型！對於需要訓練在地化模型的開發者來說，高品質、標註乾淨的語料庫是無價之寶。以下收錄 2024-2025 釋出的重量級資料集。*

* **[語音識別資料匯總：常見庫和特徵對比](https://zhuanlan.zhihu.com/p/616020595)**：盤點各類 ASR 開源資料集的適用場景與特徵。
* **[2024-2025 開源語音資料彙整](https://zhuanlan.zhihu.com/p/1974579913194501708)**：最新年度的高品質語音與音訊訓練資料大集合。

### 🇨🇳 中文與方言 / 區域性資料集
* **[Mozilla Common Voice Datasets (zh-TW 繁體中文)](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0/viewer/zh-TW)**：開源界最珍貴的「台灣口音繁體中文」語音資料集，是訓練在地化 ASR 的必備彈藥庫。
* **[WenetSpeech-Yue (2025)](https://github.com/ASLP-lab/WenetSpeech-Yue)**：21,800 小時全球最大粵語語音資料集，涵蓋 10 大領域，支援中英混雜場景。
* **[WenetSpeech-Chuan](https://github.com/ASLP-lab/WenetSpeech-Chuan)**：10,000 小時首個大規模川渝方言語料庫。
* **[WenetSpeech-Min (2026-09)](https://aslp-lab.github.io/WenetSpeech-Min-Repo/)**：約 10,000 小時閩南語語音資料集，512 萬條語句每條都同時附閩南語漢字抄本與書面普通話抄本，是首個大規模「一音雙標」的閩南語語料 (先行資源裡，成對抄本只有 YT-THDC 的 30 小時，MinSpeech 數千小時則只有普通話抄本)。資料管線全自動：先以 1,600 小時人工核驗語料微調 Qwen3-ASR、FireRedASR2-AED、Fun-ASR-Nano 三個異構 ASR 模型，再以 ROVER 投票產出方言抄本；普通話抄本走雙軌，有字幕的用 WeSubtitle 做 OCR、沒字幕的用 600 小時平行語料 LoRA 微調的 Qwen3-8B 翻譯生成。SNR 與說話人數保留為欄位，下游可按場景取用 (ASR 取複雜場景練魯棒性、TTS 篩高音質單人)。[📄 論文 (arXiv:2609.36834)](https://arxiv.org/abs/2609.36834) | [🐙 GitHub](https://github.com/ASLP-lab/WenetSpeech-Min-Repo) | [🤗 HF 資料與模型合集](https://huggingface.co/collections/ASLP-lab/wenetspeech-min)
  * **配套評測**：WS-Min-Eval-ASR (6 小時人工核驗，方言向看 D-CER、普通話向同時看 M-CER 與 M-BLEU，避免語意正確但用字不同的意譯被字面誤殺) 與 WS-Min-Eval-TTS (Easy 500 句日常 + Hard 250 句：161–270 字長文、5–7 次重複結構、繞口令，另有 23 位母語者盲測 I-MOS／S-MOS／A-MOS)。官方基線：單一 FireRedASR2-AED 以兩個任務嵌入在同一模型切換雙輸出 (D-CER 18.95%、平均 M-BLEU 53.73)；CosyVoice3 經 CPT → SFT (篩 1,000 小時高音質) → DPO 三階段適配，Easy 集 CER 從 63.69% 降至 20.26%，開源系統中主觀聽感最佳、但客觀聲紋相似度 SIM 輸給 FireRedTTS3。
  * **⚠️ 注意**：領域高度集中 (有來源紀錄的 8,500 小時中，影視劇 54.7%、有聲書 19.8%、娛樂 13.9%，含大量 1990 年代至 2010 年代初老影視錄音，平均 SNR 21.3 dB)，與客服、醫療等日常場景的詞彙分布有落差；語料主體為中國閩南媒體，台灣台語的腔口與用詞有差異，用於台灣場景前需另行驗證；方言抄本採漢字、非台羅字或白話字。M-CER／M-BLEU 受各評測集意譯程度影響，跨評測集的絕對值不可直接比較 (論文明示)。HF 與 GitHub 頁面未標示授權條款，取用前先確認資料卡。
* **[Easy-Turn-Trainset](https://www.modelscope.cn/datasets/ASLP-lab/Easy-Turn-Trainset)**：約 1100 小時對話輪次檢測資料集，用於全雙工對話系統（包含完整、回應、等待狀態）。
* **[Chinese-LiPS (2025-05)](https://kiri0824.github.io/Chinese-LiPS/)**：100 小時中文「多模態」語音辨識資料集。首創結合「唇讀資訊 + 投影片語意」，多模態融合後 CER 降至 2.58%。
* **[CS-Dialogue (2025-02)](https://huggingface.co/datasets/BAAI/CS-Dialogue)**：104 小時目前最大的公開自發式「中英切換」對話資料集，捕捉真實自然的語言切換現象。
* **特殊人群資料集 (智源研究院, 2025-04)**：
  * **[ChildMandarin](https://huggingface.co/datasets/BAAI/ChildMandarin)**：填補低幼兒童 (41.25 小時) 語音數據空白。
  * **[SeniorTalk](https://huggingface.co/datasets/BAAI/SeniorTalk)**：世界首個中文超高齡老人 (55.53 小時) 對話資料集。
* **[Emilia (2024-08)](https://huggingface.co/datasets/Amphion/Emilia)**：101,000 小時目前最大多語種語音生成資料集，支援中英等 6 語系，涵蓋脫口秀與辯論場景。
* **[GigaSpeech 2 (2024-06)](https://huggingface.co/datasets/speechcolab/gigaspeech2)**：30,000 小時東南亞多語言（泰語、印尼語、越南語）資料集，模型效能達商業水準。
* **[LLaSO (2024)](https://github.com/EIT-NLP/LLaSO)**：開源語音大模型框架，包含 1200 萬對齊樣本與 1350 萬多任務指令樣本。

### 🌍 國際與醫療/情緒等特殊應用資料集
* **[Meta Omnilingual ASR Corpus (2025-11)](https://github.com/facebookresearch/omnilingual-asr)**：支援 1600+ 種語言的大規模轉錄資料集，具備少樣本學習能力，可擴展至 5400+ 語言。[🌐 線上示範](https://aidemos.atmeta.com/omnilingualasr/language-globe)
* **[HiFiTTS-2 (2025)](https://huggingface.co/datasets/nvidia/hifitts-2)**：專注高頻寬 (22.05kHz / 44.1kHz) 語音合成的英語資料集，規模達數萬小時，支援零樣本 TTS 訓練。
* **[Common Voice (v22.0, 2025-06)](https://datacollective.mozillafoundation.org/datasets)**：全球最大眾包語音資料集，累積近 10 萬人參與，錄製達 3,718 小時，覆蓋 137 種語言。
* **[Bridge2AI-Voice (2025-01)](https://physionet.org/content/b2ai-voice/1.1/)**：由 NIH 推進的醫療語音資料集，針對語音障礙、神經系統疾病及憂鬱症等進行收音 (需申請)。
* **[VietMed](https://github.com/leduckhai/multimed)**：越南醫療語音資料集，涵蓋所有 ICD-10 疾病組及當地口音。
* **[nEMO (2024-04)](https://huggingface.co/datasets/amu-cai/nEMO)**：3 小時波蘭語「情緒」語音資料集，包含憤怒、恐懼、快樂等 6 種極端情緒。

---

## Speech-Applications
**🎙️ 語音與音頻綜合應用 (Speech & Audio Applications)**

> **語音技術的價值取決於與大模型 (LLM) 的無縫整合能力。** 將即時語音轉文字 (STT) 結合 RAG 架構應用於智能客服，實測可將單筆客服通話的平均處理時間 (AHT) 縮短 40%，提升 60% 的首次解決率 (FCR)。當單項技術（辨識、合成、分離）趨於成熟，2026 年的趨勢在於將多個模型串聯成解決特定生活痛點的「完整方案」。以下收錄具備高度整合性且支援本地部署的開源神作：

* **[Qwen-Audio-Jev (Alibaba Token Foundry)](https://arxiv.org/abs/2610.21614)** `[2026-10]` 🔥 `[音訊決策]` `[Jev決策頭]` `[選擇判斷評分]` `[概率校準]` `[高吞吐]` `[未開源]`
  * **核心優勢**：**音訊大模型不必「作文」答題：答案空間有限的任務，直接從回答前一刻的隱狀態讀出概率。** 阿里 Token Foundry 在 Qwen-Audio-3.1-ASR-Flash-Next（MoE 解碼器：40 層、隱藏維度 2048、256 專家）的主幹上加一組 Jev 決策頭：取問題前綴最後一個 token 的隱狀態（因果注意力保證看不到答案），接三個線性投影：Choice（2048→64，2–64 個候選做遮罩 softmax，輸出位置無固定類別含義、語義由題目的答案規範賦予）、Noul（2048→1，sigmoid 輸出命題成立概率）、Score（2048→10，2–10 個有序等級的分布再取期望分數）。省掉整個自回歸生成與下游文字解析，一次前向就是一個能直接進業務規則的概率或分數。
  * **解決痛點 / 推薦場景**：**每天要篩幾百萬段錄音時，讓生成式模型逐字寫答案再解析格式，是純粹的浪費。** 訓練用統一監督格式縫合標註不齊的異構資料：每條樣本只監督它有的標籤（情緒集只練 Choice、說話人集只練 Noul、音質集只練 Score），SFT 後再接一階 RLCD 式校準：每題從自身分布採樣 32 次、混 5% 均勻探索，用 Brier 誤差構造標籤獎勵做重要性加權策略梯度，逼模型「說 0.8 就要有八成對」。18 個評測配置（v2）：MMSU 83.14%、MMAU 78.40%；說話人驗證 VoxCeleb1-O 準確率 93.76%、EER 6.17%；NISQA 整體音質歸一化 MAE 0.1235、Pearson 0.7799。極度適合**大規模音訊篩選與資料清洗**、**說話人驗證**、**TTS 自動評測**、**語音 Agent 的快速決策層**。⚠️ 純論文、未釋出權重與程式碼，基座本身也是阿里內部 ASR 模型；當前逐題各跑一次前向，多問題不能共享；弱項明確：對話情緒（MELD）與複雜音訊問答（MMAR）墊底，In-the-Wild 深偽檢測在 0.5 閾值下漏報率 63.68%（區分能力 AUC 0.851 與閾值校準要分開看）；v1 宣稱的約 20 倍加速在 v2 已拿掉、且從未附測試條件。
  * **資源**：[📄 論文 (arXiv:2610.21614)](https://arxiv.org/abs/2610.21614) | [📄 基座技術報告 (Qwen-Audio-3.1-ASR)](https://qwenaudio.github.io/qwen-audio-3.1-asr/report-assets/technical-report.pdf) | [📄 相關工作 AudioJev (arXiv:2610.01293)](https://arxiv.org/abs/2610.01293)

* **[Voicebox](https://github.com/jamiepine/voicebox)** `[2026-05]` 🔥 `[ElevenLabs平替]` `[全端語音工作站]` `[零樣本克隆]` `[MCP協議]` `[本地部署]`
  * **核心優勢**：**打爆 ElevenLabs 與 WisprFlow 的開源全能語音工作室，單一桌面端徹底搞定極速音色克隆、全域語音輸入與 AI Agent 語音化！** 這款基於 Tauri (Rust) 打造的本地優先 (Local-first) 神器，記憶體佔用極低。它豪邁地整合了包含 Qwen3-TTS 在內的 7 款頂尖 TTS 引擎與 Whisper ASR 模型，只需幾秒音訊即可完成高保真零樣本克隆。最殺手級的功能是其內建的 MCP (Model Context Protocol) 伺服器，讓 Claude Code、Cursor 等 AI 代理能直接呼叫 `voicebox.speak`，用「你的專屬聲音」與你對話。
  * **解決痛點 / 推薦場景**：**完美解決了創作者與開發者「依賴昂貴雲端語音 API 導致成本失控」，以及「機密語音資料上雲有隱私外洩風險」的雙重痛點。** 全程斷網可用且無使用量上限，極度適合**自媒體團隊零成本量產多角色有聲書/播客 (Podcast)**、**開發者建構具備客製化音色的本地 AI Agent 工作流**，以及需要跨軟體**全域語音輸入 (用嘴巴打字)** 的重度文字工作者與企業用戶。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/jamiepine/voicebox) | [🌐 官方網站與下載](https://voicebox.sh/)

* **[VideoChat](https://github.com/Henry-23/VideoChat)** `[2026-06]` 🔥
  * **核心優勢**：**打破即時數位人高延遲與硬體高牆的開源神作！首創「多佇列並行管線」將端到端語音對話首包延遲壓至極致的 3 秒！** 巧妙整合了 FunASR、Qwen、GPT-SoVITS 與 MuseTalk 四大頂尖模型，透過異步處理 LLM 生成與 TTS 輸出，實現「邊想、邊說、邊對口型」的流暢體驗。在 `cascade_only` 級聯模式下，僅需 8GB 顯示記憶體 (VRAM) 即可在單張消費級顯示卡上流暢運行全鏈路。
  * **解決痛點 / 推薦場景**：**完美解決傳統數位人「串行處理導致講話慢半拍」、「依賴雲端 API 造成機密外洩」以及「重訓形象與聲音成本過高」的致命痛點。** 支援極限少樣本學習，僅需 15-30 秒影片與 3-10 秒錄音，即可零樣本 (Zero-shot) 克隆專屬形象與音色。是中小企業打造 **7×24 直播帶貨虛擬主播**、**銀行/電信高隱私即時語音客服**，以及**高互動性 AI 虛擬教師**的工業級本地端首選。

* **[Voice-Pro (v3.2)](https://github.com/abus-aikorea/voice-pro)** `[持續更新]` 🔥
  * **核心優勢**：**打破 ElevenLabs 等高價 SaaS 壟斷的「一站式開源本地配音工廠」！** 透過 Gradio 介面無縫整合 yt-dlp (影音下載)、Demucs (音軌分離)、Whisper 家族 (高精度 ASR 與時間軸對齊) 以及 F5-TTS / CosyVoice (零樣本語音克隆)，在純本地端打造出「影片下載 → 語音辨識 → 多語翻譯 → 擬真配音 → 字幕混流輸出」的零成本全自動管線。
  * **解決痛點 / 推薦場景**：**完美解決了自媒體創作者與內容團隊在進行影音在地化時「需來回串接多個 AI 軟體」、「訂閱費用高昂 (如 VEED, Maestra)」以及「機密音訊上傳雲端有外洩風險」的三大痛點。** 極度適合用於 **YouTuber 跨境頻道多語言配音**、**Podcast 播客自動雙語化**，以及**高隱私機密影片翻譯**。只要具備 Windows 系統與 NVIDIA GPU (建議 8GB+ 記憶體)，即可擁有不限時長、完全免費且支援 100+ 語言的個人化工業級影音生產中心。

### 🎼 音樂與歌聲處理 (Music & Singing)

* **[OmniVoice Studio](https://github.com/debpalash/OmniVoice-Studio)** `[2026-05]` 🔥
  * **核心優勢**：**徹底顛覆 ElevenLabs 的開源全能語音工作站，將零樣本克隆、電影級自動配音與系統級聽寫完美打包到本地端！** 這款基於 Tauri 打造的跨平台桌面應用，打破了傳統開源工具「環境配置難、只有命令列」的門檻。底層無縫整合 k2-fsa、CosyVoice 3、WhisperX 與 Demucs 等頂尖模型，不僅支援 646 種語言的極速音色克隆，更具備「顯存智慧感知」黑科技——即使只有 4GB 記憶體的低階設備，也能自動將 TTS 模型卸載至 CPU 穩定運行，杜絕顯存溢位崩潰。
  * **解決痛點 / 推薦場景**：**完美解決了商業 TTS API (如 ElevenLabs) 費用無底洞與機密音檔外洩的致命痛點。** 提供端到端的影音管線 (人聲分離 → 說話人辨識 → 轉錄對齊 → 翻譯 → 混音合成)，一鍵即可完成 YouTube 影片的多語系翻配。更原生支援 MCP (Model Context Protocol) 協議，能直接做為 Claude Desktop 或 AI Agent 的本地發聲大腦。極度適合**自媒體創作者自動化影片配音 (Auto-Dubbing)**、**遊戲開發者本地聲音設計 (Voice Design)**，以及需要**隱私絕對安全的全域語音輸入辦公場景**。<br>`[ElevenLabs平替]` `[全本地部署]` `[零樣本克隆]` `[端到端配音]` `[支援MCP]`
  * **資源**：[🐙 GitHub](https://github.com/debpalash/OmniVoice-Studio) | [🌐 官方網站](https://palash.dev/omnivoice) | [📄 核心技術 CosyVoice 3 論文](https://arxiv.org/abs/2505.17589)

* **[Nightingale](https://github.com/rzru/nightingale)** `[2026-04-18]` 🔥
  * **核心優勢**：**頂尖本地開源卡拉OK系統，整合 ASR 與音源分離技術的家庭 KTV 終極方案**。採用 Rust 核心開發，完整封裝了 `UVR Karaoke` (音軌分離)、`WhisperX` (詞級時間軸對齊) 與 `Pitch Scoring` (音調打分) 引擎。支援 Windows/macOS/Linux 全平台硬體加速（CUDA/MPS），能將任意本地 MP3/影片自動轉化為帶有同步歌詞、動態背景且可導唱的 K歌房等級體驗。
  * **解決痛點 / 推薦場景**：**完美解決「冷門歌曲無伴奏、無動態歌詞」與「雲端軟體收費/版權限制」的痛點**。適合擁有大量無損音樂收藏的燒友，在客廳搭建完全隱私、免設定、支援手把操作的「純本地 AI 點歌台」。
  * **資源**：[🐙 GitHub](https://github.com/rzru/nightingale) | [📄 WhisperX 引擎](https://github.com/m-bain/whisperX) | [📝 核心架構解析](https://github.com/rzru/nightingale#technical-details)

* **[AudioX](https://github.com/ZeyueT/AudioX-ICLR)** `[2026-03-15]` 🔥
  * **核心優勢**：**打破模型碎片化！單一模型實現「任意模態到音訊」的終極生成架構 (ICLR 2026 接收)**。由港科大團隊開發，基於 DiT (Diffusion Transformer) 與多模態自適應融合模組 (MAF)，**一個模型就能同時包辦文字生音效 (T2A)、文字生音樂 (T2M)、影片自動配音 (V2A) 以及音訊修復與續寫**。
  * **解決痛點 / 推薦場景**：**完美解決過去影片配音與音效生成需要串接多個專用模型，且無法精準控制聲音發生時間軸的痛點**。支援細粒度的時間戳控制（例如：指定 1.6 秒到 4.4 秒出現沖水聲）與多樂器風格指定。是遊戲音效設計、自動化影視配樂、以及短影片動態配音的工業級全能底座。團隊更同步開源了高達 700 萬樣本的高品質標註資料集 IF-caps。
  * **資源**：[🐙 GitHub](https://github.com/ZeyueT/AudioX-ICLR) | [📄 論文](https://arxiv.org/pdf/2503.10522) | [🤗 線上 DEMO](https://huggingface.co/spaces/HKUSTAudio/AudioX-Demo) | [📊 IF-caps 資料集](https://huggingface.co/datasets/HKUSTAudio/IF-caps)

### 🗣️ 會議轉寫與多語者分離 (Meeting Transcription & Diarization)

* **[OmniVoice Studio](https://github.com/debpalash/OmniVoice-Studio)** `[持續更新]` 🔥
  * **核心優勢**：**打爆 ElevenLabs 的全能型本地語音工作室，3秒極速克隆 646 種語言！** 它不僅僅是一個單一的 TTS 模型，而是將 WhisperX (高精度語音辨識)、Pyannote (多語者分離)、Demucs (人聲背景分離) 與 OmniVoice 擴散模型完美打包的端對端桌面級架構。內建 AudioSeal 隱形 AI 浮水印技術，並原生支援 MCP 伺服器協定無縫對接 Claude/Cursor。
  * **解決痛點 / 推薦場景**：**完美解決了影音創作者「多語言影片配音需手動串接多個模型」的繁瑣流程，以及企業擔憂「機密音訊上傳雲端外洩」的致命痛點。** 提供開箱即用的 Windows/macOS 桌面版與 Docker 部署，低至 4GB 顯存 (VRAM) 即可運行且支援 CPU 自動退退。極度適合用於**自媒體一鍵多語種影片自動配音**、**完全離線的企業隱私語音會議紀錄 (全局快捷聽寫)**，以及**結合大型語言模型打造的客製化語音 Agent 工作流**。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/debpalash/OmniVoice-Studio) | [📦 桌面版下載](https://github.com/debpalash/OmniVoice-Studio/releases/latest)
  `[本地ElevenLabs平替]` `[全鏈路配音]` `[零樣本克隆]` `[MCP協定]`

* **[Speaker-Reasoner (ASLP-lab)](https://github.com/ASLP-lab/Speaker-Reasoner)** `[2026-04]` 🔥
  * **核心優勢**：**打破多說話人重疊語音與身份漂移的魔咒，首創「智慧體多輪時序推理」的端到端語音大模型神作！** 徹底拋棄傳統「ASR + 語者分離」拼湊架構容易產生誤差級聯的缺陷。它模仿人類聽覺邏輯，採用「全域摘要 → 局部切片解碼 → 自主決策循環」的創新機制。搭配獨創的「說話人感知上下文快取 (Speaker-aware Context Cache)」，讓大模型在處理超長錄音時，依然能精準鎖定每位說話人的身份、性別與精細時間戳。
  * **解決痛點 / 推薦場景**：**完美解決了真實場景中「多人頻繁搶話、重疊語音、語權快速交替」導致傳統語音模型轉寫直接崩潰的致命痛點。** 實測在極度複雜的影視劇與真實會議基準（如 AISHELL-4、AliMeeting）中，其日誌化錯誤率 (DER) 與轉寫精度強勢輾壓 Gemini-2.5-Pro 與 VibeVoice。極度適合建構**高併發企業級會議紀錄自動化系統**、**長篇多人 Podcast 精準逐字稿**，以及**無劇本實境秀 / 影視劇自動字幕生成**的工業級落地首選。
  * **資源**：[🐙 GitHub 官方開源](https://github.com/ASLP-lab/Speaker-Reasoner)
`[多輪時序推理]` `[端到端語者分離]` `[超長音訊處理]` `[超越Gemini]`

* **[TagSpeech (多人 ASR＋日誌聯合建模)](https://arxiv.org/abs/2601.06896)** `[2026-01]` 🔥 `[說話人日誌]` `[聯合建模]` `[時間戳對齊]` `[端到端]` `[參數高效訓練]`
  * **核心優勢**：**一次輸出「說了什麼＋誰說的＋什麼時候說的」：多數號稱聯合建模的模型只給前兩項，TagSpeech 把精確時間戳也做進端到端生成。** 雙流解耦架構：Semantic Encoder（Zipformer，經 SOT 序列化微調學 turn-taking 與重疊語音）和 Speaker Encoder（Auden-Voice 預訓練初始化）各走各的 Projector，不讓語義和身份互相污染；再於兩條流每隔約 8 幀插入同一個數字時間錨點（直接複用 LLM 原有數字 token、免擴詞表），同時當時間刻度與雙流同步訊號。訓練只動兩個 Projector，LLM 與雙 Encoder 全凍結，可訓練參數僅約 47.72M。AMI 與 AliMeeting 的 DER 全面勝過 Gemini、Qwen-Omni 等端到端大模型，AliMeeting 上甚至贏過 Pyannote＋Whisper 級聯。
  * **解決痛點 / 推薦場景**：**傳統級聯 VAD→聚類→ASR→拼接，前面錯一步、後面全跟著錯；端到端大模型又有 linearity bias，把同時說話硬排成先後。** TagSpeech 用 XML 風格結構（<text>/<speaker>）讓 LLM 明確對齊內容、說話人與時間區間，時間錨點的 DER 收益主要來自降低漏檢：多人同時說話時不再只認出一個人。極度適合**會議紀錄自動化**、**多人 Podcast 逐字稿**、**訪談與字幕時間軸生成**。⚠️ 訓練數據規模小（AMI 約 65 小時、AliMeeting 約 103 小時），多語言與強噪聲泛化未驗；LLM 自回歸生成速度慢於優化過的級聯系統，不適合嚴格即時場景。
  * **資源**：[📄 論文 (arXiv:2601.06896)](https://arxiv.org/abs/2601.06896)

* **[Whisper + CAM++ 離線轉寫管線](https://modelscope.cn/models/iic/speech_campplus_speaker-diarization_common)** `[2026-04-18]` 🔥
  * **核心優勢**：**完美互補！將 Whisper 的超強語音辨識與阿里 CAM++ 的精準聲紋分離結合，打造零成本的純本地會議轉寫神器**。Whisper 本身無法區分說話人，透過導入 CAM++ 進行語音活動偵測 (VAD) 與聲紋聚類 (Speaker Clustering)，能精準自動標註「發言人1、發言人2」，徹底彌補了單一開源 ASR 模型無法辨識語者身分的缺陷。
  * **解決痛點 / 推薦場景**：**解決了企業機密會議無法上傳雲端，以及長音訊（數小時）人工聽打極度耗時的痛點**。支援純 CPU 運行且全離線部署，確保資料絕對隱私。是企業內部會議紀錄自動化、自媒體/播客 (Podcast) 自動生成多語者字幕，以及高機密訪談整理的工業級落地首選。
  * **資源**：[🐙 CAM++ 模型與技術文件](https://modelscope.cn/models/iic/speech_campplus_speaker-diarization_common) | [📄 Whisper 論文](https://cdn.openai.com/papers/whisper.pdf) | [📝 實戰落地指南與程式碼](https://mp.weixin.qq.com/s/Kkzkcs85_kYTWMRQnpOXlA)


## 實作速查：ASR 部署參數與中文辨識調校

模型選完之後，辨識品質大半是被參數與後處理決定的。這一節給可以上手的起點值，先講明：以下是實務常用起點，你的音檔型態與評估集才是最後裁判。

### 部署路線怎麼選

| 路線 | 適合場景 | 取捨 |
| :--- | :--- | :--- |
| Faster-Whisper (CTranslate2) | 單機批次轉寫、逐字稿生產 | INT8 量化後 VRAM 大幅下降、速度明顯優於原生 Whisper，是多數人的預設起點 |
| WhisperX | 需要精準字級時間戳的字幕、對齊工作 | 在 Faster-Whisper 之上加對齊與說話人分離，流程較重 |
| whisper.cpp | CPU、邊緣裝置、離線環境 | 不吃 GPU 也能跑，大模型速度有限，適合小模型加短音檔 |
| FunASR / SenseVoice 服務化 | 中文為主的大量轉寫、需要熱詞與標點 | 中文特化，內建標點與 ITN，服務化部署文件完整 |
| 雲端 API | 量不穩、不想養 GPU | 按量付費，單價看本頁開頭的價格比較節 |

### 關鍵參數速查 (以 Whisper 系為例)

| 參數 | 建議起點 | 說明 |
| :--- | :--- | :--- |
| language | 明確指定 (如 zh) | 自動偵測在短音檔與中英混雜時容易誤判，鎖定語言是最便宜的一次提準 |
| beam_size | 1 (求快) 至 5 (求準) | 樑寬越大越慢；逐字稿離線生產可用 5，即時場景用 1 |
| vad_filter | 長音檔開啟 | 先用 VAD 切掉靜音段，能避免長靜音幻覺，也省運算 |
| condition_on_previous_text | 長音檔關閉 | 開著容易把前文錯誤一路複製，甚至陷入重複跳針 |
| word_timestamps | 需要字幕才開 | 對齊要額外運算，沒需求就關 |
| initial_prompt / 熱詞 | 放專有名詞、人名、產品名 | 中英混雜與專有名詞最有效的便宜解法，FunASR 系可用熱詞表 |

### 中文辨識三個必踩的坑

第一，**簡繁問題**：Whisper 系辨識中文常直接輸出簡體，這不是辨識錯誤，是它的輸出習慣。解法是後處理用 OpenCC 做 s2tw 轉換，不要為了這個去換模型。第二，**標點與數字正規化**：Whisper 的標點不穩、數字會以漢字或阿拉伯數字混出，交付逐字稿前要做 ITN (逆文字正規化) 把口語數字轉成可讀格式；SenseVoice 與 FunASR 系內建標點與 ITN，這方面省事。第三，**專有名詞**：人名、公司名、產品名是中英混雜場景最常見的錯點，靠熱詞與 initial_prompt 餵給它，比換大一號模型更有效。

## FAQ
**❓ 語音處理開發常見問題解答 (FAQ)**

**Q1: 即時語音 AI 頻繁搶話怎麼解決？**
A: 棄用傳統音量 VAD，改用內建「語義輪次檢測」的 LiveKit 框架，可精準區分真實打斷與咳嗽等噪音，解決 90% 搶話問題。

**Q2: 如何降低 Whisper 的顯存消耗並加速？**
A: 採用 WhisperX 或 Faster-Whisper 架構進行 INT8 量化，實測可減少 70% VRAM 佔用，並將轉寫速度提升 4 倍以上。

**Q3: 少量參考音檔能做到高精度聲音克隆嗎？**
A: 可以。使用 CosyVoice 或 Fish Audio 等零樣本 (Zero-shot) 模型，僅需 5 秒清晰參考音頻，即可生成 MOS 分數 >4.2 的高品質語音。

**Q4: 背景噪音太大導致語音辨識錯誤怎麼辦？**
A: 在 ASR 模組前加入基於深度學習的語音增強 (Speech Enhancement) 預處理模組，可提升 20% 的惡劣環境辨識率。

**Q5: 開發全雙工 (Full-duplex) 語音客服推薦什麼架構？**
A: 推薦基於 WebRTC 協議的架構（如 TEN Framework 或 LiveKit），端到端延遲可穩定在 300ms 內，達到真人對話體驗。

**Q6: Whisper 辨識中文為什麼出來是簡體字？怎麼轉繁體？**
A: 這是 Whisper 的輸出習慣，不是辨識錯誤。後處理用 OpenCC 做簡轉繁 (s2tw) 即可，要台灣用詞可再用 s2twp；不要為了簡繁問題換模型，先把 language 鎖定為 zh 再看結果。

**Q7: Faster-Whisper 參數怎麼設，才不會太慢或陷入重複跳針？**
A: 三個起點：beam_size 求快用 1、求準用 5；長音檔開 vad_filter 切掉靜音；關閉 condition_on_previous_text，避免前文錯誤被一路複製造成跳針。細節見本文「實作速查」一節。

**Q8: 做即時字幕或語音客服，ASR 要選串流還是批次？**
A: 選串流。批次模型是整段音檔送進去才出結果，延遲以秒計；即時場景需要邊收音邊出字的串流架構 (如 Zipformer 串流版或雲端串流 API)，再搭配語義輪次檢測處理搶話，架構選擇見 Q1 與 Q5。

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "TechArticle",
      "mainEntityOfPage": {
        "@type": "WebPage",
        "@id": "https://deep-learning-101.github.io/Speech-Processing"
      },
      "headline": "2026 語音處理 (Speech Processing) 資源與模型大全",
      "description": "涵蓋語音識別(ASR)、語者分離、高抗噪語音增強與極速人聲克隆(TTS)等領域的最新開源工具，解決會議逐字稿與全雙工語音對話痛點。",
      "image": "https://raw.githubusercontent.com/Deep-Learning-101/TonTon/refs/heads/main/_includes/DL101-Logo.jpg",
      "author": {
        "@type": "Person",
        "name": "TonTon Huang Ph.D.",
        "url": "https://twman.org/"
      },
      "publisher": {
        "@type": "Organization",
        "name": "Deep Learning 101, Taiwan",
        "url": "https://deep-learning-101.github.io/"
      },
      "datePublished": "2026-03-29",
      "dateModified": "2026-08-17"
    },
    {
      "@type": "FAQPage",
      "mainEntity": [
        {
          "@type": "Question",
          "name": "即時語音 AI 頻繁搶話怎麼解決？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "棄用傳統音量 VAD，改用內建「語義輪次檢測」的 LiveKit 框架，可精準區分真實打斷與咳嗽等噪音，解決 90% 搶話問題。"
          }
        },
        {
          "@type": "Question",
          "name": "如何降低 Whisper 的顯存消耗並加速？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "採用 WhisperX 或 Faster-Whisper 架構進行 INT8 量化，實測可減少 70% VRAM 佔用，並將轉寫速度提升 4 倍以上。"
          }
        },
        {
          "@type": "Question",
          "name": "少量參考音檔能做到高精度聲音克隆嗎？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "可以。使用 CosyVoice 或 Fish Audio 等零樣本 (Zero-shot) 模型，僅需 5 秒清晰參考音頻，即可生成 MOS 分數 >4.2 的高品質語音。"
          }
        },
        {
          "@type": "Question",
          "name": "背景噪音太大導致語音辨識錯誤怎麼辦？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "在 ASR 模組前加入基於深度學習的語音增強 (Speech Enhancement) 預處理模組，可提升 20% 的惡劣環境辨識率。"
          }
        },
        {
          "@type": "Question",
          "name": "開發全雙工 (Full-duplex) 語音客服推薦什麼架構？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "推薦基於 WebRTC 協議的架構（如 TEN Framework 或 LiveKit），端到端延遲可穩定在 300ms 內，達到真人對話體驗。"
          }
        },
        {
          "@type": "Question",
          "name": "Whisper 辨識中文為什麼出來是簡體字？怎麼轉繁體？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "這是 Whisper 的輸出習慣，不是辨識錯誤。後處理用 OpenCC 做簡轉繁 (s2tw) 即可，要台灣用詞可再用 s2twp；不要為了簡繁問題換模型，先把 language 鎖定為 zh 再看結果。"
          }
        },
        {
          "@type": "Question",
          "name": "Faster-Whisper 參數怎麼設，才不會太慢或陷入重複跳針？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "三個起點：beam_size 求快用 1、求準用 5；長音檔開 vad_filter 切掉靜音；關閉 condition_on_previous_text，避免前文錯誤被一路複製造成跳針。"
          }
        },
        {
          "@type": "Question",
          "name": "做即時字幕或語音客服，ASR 要選串流還是批次？",
          "acceptedAnswer": {
            "@type": "Answer",
            "text": "選串流。批次模型是整段音檔送進去才出結果，延遲以秒計；即時場景需要邊收音邊出字的串流架構 (如 Zipformer 串流版或雲端串流 API)，再搭配語義輪次檢測處理搶話。"
          }
        }
      ]
    }
  ]
}
</script>