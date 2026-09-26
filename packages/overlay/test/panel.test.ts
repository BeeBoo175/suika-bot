import { describe, expect, it } from "vitest";
import { createControlPanel } from "../src";

type Listener = (event: { target: unknown; stopped?: boolean; stopPropagation(): void }) => void;

/** Minimal DOM stand-in: enough to build the panel and observe the document-level shield. */
function fakeDom() {
  const listeners = new Map<string, { listener: Listener; capture: boolean }[]>();
  const makeElement = (): Record<string, unknown> => {
    const element: Record<string, unknown> = {
      style: {},
      children: [] as unknown[],
      addEventListener: () => undefined,
      appendChild(child: unknown) {
        (element.children as unknown[]).push(child);
      },
      append(...children: unknown[]) {
        (element.children as unknown[]).push(...children);
      },
      replaceChildren: () => undefined,
      remove: () => undefined,
      contains(target: unknown) {
        return target === element || (element.children as unknown[]).some((child) => child === target);
      },
    };
    return element;
  };
  const created: Record<string, unknown>[] = [];
  const document = {
    getElementById: () => null,
    createElement: () => {
      const element = makeElement();
      created.push(element);
      return element;
    },
    body: { appendChild: () => undefined },
    addEventListener(type: string, listener: Listener, capture?: boolean) {
      listeners.set(type, [...(listeners.get(type) ?? []), { listener, capture: capture === true }]);
    },
    removeEventListener(type: string, listener: Listener) {
      listeners.set(
        type,
        (listeners.get(type) ?? []).filter((entry) => entry.listener !== listener),
      );
    },
  };
  return { document: document as unknown as Document, listeners, created };
}

class FakeNode {}

describe("control panel input shield", () => {
  it("stops presses inside the panel at the document capture phase and nothing else", () => {
    const { document, listeners, created } = fakeDom();
    createControlPanel(document);
    const panelElement = created[0]!;
    Object.setPrototypeOf(panelElement, FakeNode.prototype);
    (globalThis as { Node?: unknown }).Node = FakeNode;

    const entry = listeners.get("pointerup")![0]!;
    expect(entry.capture).toBe(true);

    const inside = {
      target: panelElement,
      stopPropagation: () => {
        inside.stopped = true;
      },
      stopped: false,
    };
    entry.listener(inside);
    expect(inside.stopped).toBe(true);

    const outsideTarget = Object.setPrototypeOf({}, FakeNode.prototype);
    const outside = {
      target: outsideTarget,
      stopPropagation: () => {
        outside.stopped = true;
      },
      stopped: false,
    };
    entry.listener(outside);
    expect(outside.stopped).toBe(false);
  });

  it("removes the shield when destroyed", () => {
    const { document, listeners } = fakeDom();
    const panel = createControlPanel(document);
    expect(listeners.get("pointerdown")).toHaveLength(1);
    panel.destroy();
    expect(listeners.get("pointerdown")).toHaveLength(0);
  });
});
