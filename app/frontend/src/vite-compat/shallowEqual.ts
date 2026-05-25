type CompareFn = (left: unknown, right: unknown, key?: string) => boolean | undefined;

function shallowEqual(
  left: unknown,
  right: unknown,
  compare?: CompareFn,
  compareContext?: unknown
): boolean {
  const initial = compare?.call(compareContext, left, right);
  if (initial !== undefined) {
    return Boolean(initial);
  }

  if (left === right) {
    return true;
  }

  if (
    typeof left !== "object" ||
    left === null ||
    typeof right !== "object" ||
    right === null
  ) {
    return false;
  }

  const leftRecord = left as Record<string, unknown>;
  const rightRecord = right as Record<string, unknown>;
  const leftKeys = Object.keys(leftRecord);

  if (leftKeys.length !== Object.keys(rightRecord).length) {
    return false;
  }

  return leftKeys.every((key) => {
    if (!Object.prototype.hasOwnProperty.call(rightRecord, key)) {
      return false;
    }

    const result = compare?.call(compareContext, leftRecord[key], rightRecord[key], key);
    return result === false ? false : result !== undefined || leftRecord[key] === rightRecord[key];
  });
}

export default shallowEqual;
