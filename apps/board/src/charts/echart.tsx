import type { EChartsCoreOption } from "echarts/core";
import { useEffect, useRef, useState } from "react";
import type { Chart } from "./engine";

/** Every chart on the site. The chart library is big, so it loads on its own,
 *  after the page, and only where there is a chart. */
export function EChart({ option, height = 320 }: { option: EChartsCoreOption; height?: number }) {
  const elRef = useRef<HTMLDivElement | null>(null);
  const [chart, setChart] = useState<Chart | null>(null);

  useEffect(() => {
    const el = elRef.current;
    if (!el) return;
    let stop = () => {};
    let gone = false;
    import("./engine").then(({ init }) => {
      if (gone) return;
      const made = init(el);
      const observer = new ResizeObserver(() => made.resize());
      observer.observe(el);
      setChart(made);
      stop = () => {
        observer.disconnect();
        made.dispose();
      };
    });
    return () => {
      gone = true;
      stop();
      setChart(null);
    };
  }, []);

  useEffect(() => {
    if (chart && !chart.isDisposed()) chart.setOption(option, true);
  }, [chart, option]);

  return <div ref={elRef} style={{ width: "100%", height }} />;
}
