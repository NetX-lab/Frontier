import React, { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart, BarChart, ScatterChart, HeatmapChart } from "echarts/charts";
import {
  AxisPointerComponent,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  TitleComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsCoreOption } from "echarts/core";

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  HeatmapChart,
  AxisPointerComponent,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  TitleComponent,
  CanvasRenderer,
]);

export interface EChartPanelProps {
  option: EChartsCoreOption;
  height?: number;
  className?: string;
  group?: string;
  resolvedTheme?: "light" | "dark";
  onDataZoom?: (range: { start: number; end: number }) => void;
}

function supportsCanvas2d(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas && typeof canvas.getContext === "function" && canvas.getContext("2d"));
  } catch {
    return false;
  }
}

export const EChartPanel: React.FC<EChartPanelProps> = ({
  option,
  height = 280,
  className = "",
  group,
  resolvedTheme = "light",
  onDataZoom,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const onDataZoomRef = useRef(onDataZoom);
  onDataZoomRef.current = onDataZoom;

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !supportsCanvas2d()) return;
    const instance = echarts.init(el, resolvedTheme === "dark" ? "dark" : undefined, {
      renderer: "canvas",
    });
    if (group) {
      instance.group = group;
      echarts.connect(group);
    }
    const handleZoom = (params: unknown) => {
      const cb = onDataZoomRef.current;
      if (!cb || !params || typeof params !== "object") return;
      const p = params as {
        start?: number;
        end?: number;
        batch?: Array<{ start?: number; end?: number }>;
      };
      const item = Array.isArray(p.batch) && p.batch.length > 0 ? p.batch[0] : p;
      if (typeof item.start === "number" && typeof item.end === "number") {
        cb({ start: item.start, end: item.end });
      }
    };
    instance.on("datazoom", handleZoom);
    chartRef.current = instance;

    const ro = new ResizeObserver(() => {
      instance.resize();
    });
    ro.observe(el);

    return () => {
      instance.off("datazoom", handleZoom);
      ro.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, [group, resolvedTheme]);

  useEffect(() => {
    if (!chartRef.current) return;
    chartRef.current.setOption(
      {
        backgroundColor: "transparent",
        ...option,
      },
      { notMerge: true },
    );
  }, [option, resolvedTheme]);

  return (
    <div
      ref={containerRef}
      className={className}
      style={{ width: "100%", height }}
    />
  );
};
