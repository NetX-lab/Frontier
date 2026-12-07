import React, { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart, BarChart, ScatterChart, HeatmapChart } from "echarts/charts";
import {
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
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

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
    chartRef.current = instance;

    const ro = new ResizeObserver(() => {
      instance.resize();
    });
    ro.observe(el);

    return () => {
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
