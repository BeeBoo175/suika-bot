import { describe, expect, it } from "vitest";
import { GameSession } from "../src";

const clock = (second: number) => new Date(2026, 10, 18, 12, 0, second);

describe("game session", () => {
  it("names a game when physics first steps and keeps the name while it runs", () => {
    const session = new GameSession();
    expect(session.update(1_000, null, true, clock(0))).toMatchObject({ over: false, change: null });
    const first = session.update(1_100, 1_090, true, clock(1));
    expect(first).toMatchObject({ over: false, change: "started", gameId: "20261118-120001" });
    expect(session.update(1_200, 1_190, true, clock(2))).toMatchObject({ change: null, gameId: first.gameId });
  });

  it("reports a game ending once, then a new game starting once with a new id", () => {
    const session = new GameSession();
    session.update(1_000, 990, true, clock(1));
    expect(session.update(4_000, 1_000, true, clock(4))).toMatchObject({ over: true, change: "ended" });
    expect(session.update(4_100, 1_000, true, clock(4))).toMatchObject({ over: true, change: null });
    const next = session.update(6_000, 5_990, true, clock(6));
    expect(next).toMatchObject({ over: false, change: "started", gameId: "20261118-120006" });
  });

  it("does not count a hidden tab as a game ending", () => {
    const session = new GameSession();
    session.update(1_000, 990, true, clock(1));
    expect(session.update(9_000, 1_000, false, clock(9))).toMatchObject({ over: false, change: null });
  });
});
