const get = async (path, obj) => {
  const res = await fetch(
    "/api/" + path,
    obj
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(obj),
        }
      : {},
  );
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
};
Vue.createApp({
  data: () => ({
    pages: ["全景总览", "数据管理", "模型验证", "评测分析"],
    p: 0,
    cat: {},
    d: "D01",
    tid: "",
    run: null,
    r: null,
    cid: "",
    th: "",
    msg: "",
    busy: false,
    filter: "全部",
    reviewer: "",
    note: "",
    verdict: "已核验",
    names: {
      D01: "DeepPCB",
      D02: "MVTec AD",
      D03: "Casting",
      D04: "MIMII Pump",
      D05: "MIMII DUE",
    },
    classes: ["", "断路", "短路", "鼠咬", "毛刺", "残铜", "针孔"],
    raw: {
      D01: "pcb.zip",
      D02: "screw.tar.xz",
      D03: "cast",
      D04: "pump.zip",
      D05: "due.zip",
    },
    formats: {
      D01: "640 × 640 · 6 类框标注",
      D02: "1024 × 1024 · 螺丝异常掩膜",
      D03: "300 × 300 · 叶轮 OK / NG",
      D04: "16 kHz · 8 通道取首通道 · 0 dB",
      D05: "16 kHz · 单通道 · 源域 / 目标域",
    },
    mainMetrics: {
      D01: ["mAP50", "precision", "recall", "F1"],
      D02: ["AUROC", "pixel_AUROC", "AUPRO", "recall"],
      D03: ["accuracy", "precision", "recall", "F1"],
      D04: ["AUROC", "AUPRC", "F1", "recall"],
      D05: ["source AUROC", "target AUROC", "source recall", "target recall"],
    },
  }),
  computed: {
    keys() {
      return Object.keys(this.cat.data);
    },
    info() {
      return this.cat.data[this.d];
    },
    total() {
      return this.keys.reduce((n, k) => n + this.cat.data[k].total, 0);
    },
    size() {
      return this.keys.reduce((n, k) => n + this.cat.data[k].size, 0);
    },
    verified() {
      return Object.values(this.cat.reviews).filter(
        (x) => x.verdict === "已核验",
      ).length;
    },
    runs() {
      return this.cat.runs.filter((x) => x.dataset_id === this.d);
    },
    filtered() {
      return (this.run?.items || []).filter(
        (x) =>
          this.filter === "全部" ||
          (this.filter === "抽检队列"
            ? this.cat.queue.includes(x.case_id) &&
              this.cat.reviews[x.case_id]?.verdict !== "已核验"
            : this.filter === "待核验"
              ? this.cat.reviews[x.case_id]?.verdict !== "已核验"
              : this.filter === "问题样本"
                ? x.error
                : x.error === this.filter),
      );
    },
    audio() {
      return this.d > "D03";
    },
    url() {
      return "/api/evidence/" + this.tid + "/" + this.cid + "/";
    },
    truth() {
      return this.d === "D01"
        ? this.r.ground_truth.boxes.length + " 框"
        : this.r.expected_output.y
          ? "NG"
          : "OK";
    },
    actual() {
      return this.d === "D01"
        ? this.r.matches.length + " 框"
        : this.r.pred
          ? "NG"
          : "OK";
    },
  },
  methods: {
    fmt(x) {
      return x == null ? "—" : x.toFixed(4);
    },
    primary(k) {
      return k === "D05" ? "AUROC" : this.mainMetrics[k][0];
    },
    base(k) {
      return this.cat.runs.filter(
        (x) =>
          x.dataset_id === k &&
          x.status === "completed" &&
          x.selection_sha256 === this.cat.data[k].selection,
      )[0];
    },
    async go(i) {
      await this.choose(this.d, i);
    },
    async choose(k, i) {
      this.p = i;
      this.d = k;
      this.th = "";
      this.msg = "";
      this.run = this.r = null;
      window.scrollTo(0, 0);
      if (i >= 2)
        await this.open(this.base(k)?.task_id || this.runs[0]?.task_id);
    },
    async open(t) {
      this.run = this.r = null;
      this.tid = t;
      if (!t) return;
      let run = await get("tasks/" + t);
      if (t !== this.tid || run.dataset_id !== this.d) return;
      this.run = run;
      this.filter = this.p === 3 && run.badcases ? "问题样本" : "全部";
      await this.pick(this.filtered[0]?.case_id);
    },
    async pick(c) {
      this.r = null;
      this.cid = c;
      this.note = "";
      this.verdict = "已核验";
      if (!c) return;
      const row = await get("tasks/" + this.tid + "/case/" + c);
      if (c === this.cid && row.task_id === this.tid) this.r = row;
    },
    next(n) {
      let a = this.filtered;
      if (a.length)
        this.pick(
          a[
            (a.findIndex((x) => x.case_id === this.cid) + n + a.length) %
              a.length
          ].case_id,
        );
    },
    async submit(batch) {
      this.busy = true;
      this.msg = "正在提交推理…";
      try {
        const d = this.d,
          { task_id: t } = await get("tasks", {
            dataset_id: d,
            model_version: "v0.2.0",
            case_id: batch ? null : this.cid,
            threshold: this.th === "" ? null : Number(this.th),
          });
        let a;
        do {
          await new Promise((ok) => setTimeout(ok, 500));
          a = await get("tasks/" + t);
          this.msg = t + " · " + a.status;
        } while (["queued", "running"].includes(a.status));
        this.cat = await get("catalog");
        if (this.d === d) await this.open(t);
      } catch (e) {
        this.msg = e.message;
      } finally {
        this.busy = false;
      }
    },
    async save() {
      try {
        await get("tasks/" + this.tid + "/review/" + this.cid, {
          reviewer: this.reviewer,
          note: this.note,
          verdict: this.verdict,
        });
        this.cat = await get("catalog");
        this.msg = "已记录核验意见";
        this.note = "";
        if (["待核验", "抽检队列"].includes(this.filter))
          this.pick(this.filtered[0]?.case_id);
      } catch (e) {
        this.msg = e.message;
      }
    },
    async replay() {
      this.msg = "正在复算…";
      let x = await get("tasks/" + this.tid + "/replay");
      this.msg =
        JSON.stringify(x) === JSON.stringify(this.run.metrics)
          ? "复算一致 · 已核对保存的预测"
          : "指标有差异，请查看实验版本";
    },
  },
  async mounted() {
    this.cat = await get("catalog");
    await this.go(
      [1, 2, 3, 4].includes(+location.search.slice(3))
        ? Number(location.search.slice(3)) - 1
        : 0,
    );
  },
}).mount("#app");
