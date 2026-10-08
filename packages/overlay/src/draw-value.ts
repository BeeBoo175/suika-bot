/**
 * The value of a board before the next fruit is dealt: the bag-weighted average of the values after
 * each fruit it can still deal, with a share `riskAversion` of the worst of them mixed in. A move that
 * is fine for most fruit but fatal for one then ranks lower. Mirrors `_bag_expected_values` in
 * learner/src/suika_learner/search.py.
 *
 * `values` holds one value per entry of `draws` starting at `offset`.
 */
export function blendedDrawValue(
  draws: readonly { readonly weight: number }[],
  values: ArrayLike<number>,
  offset: number,
  riskAversion: number,
): number {
  let expected = 0;
  let worst = Infinity;
  draws.forEach((draw, index) => {
    const value = values[offset + index]!;
    expected += draw.weight * value;
    worst = Math.min(worst, value);
  });
  if (riskAversion <= 0 || !Number.isFinite(worst)) {
    return expected;
  }
  return (1 - riskAversion) * expected + riskAversion * worst;
}
