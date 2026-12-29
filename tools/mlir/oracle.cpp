#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::affine;

static llvm::StringRef classify(func::FuncOp function) {
  if (!function.getBody().hasOneBlock())
    return "unknown";
  auto &block = function.getBody().front();
  auto loop = dyn_cast<AffineForOp>(block.front());
  if (!loop || loop->getNextNode() != block.getTerminator() ||
      !isa<func::ReturnOp>(block.getTerminator()) || loop.getStepAsInt() != 1 ||
      loop.getNumIterOperands() != 0)
    return "unknown";

  SmallVector<MemRefAccess> accesses;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (!isa<AffineLoadOp, AffineStoreOp>(op))
      return "unknown";
    MemRefAccess access(&op);
    if (access.getRank() != 1 ||
        (!accesses.empty() && access.memref != accesses.front().memref))
      return "unknown";
    accesses.push_back(access);
  }
  if (accesses.empty())
    return "unknown";

  // Ordered pairs include anti-dependences and stores to a fixed location.
  bool failed = false;
  for (const auto &source : accesses)
    for (const auto &target : accesses) {
      if (!source.isStore() && !target.isStore())
        continue;
      auto result = checkMemrefAccessDependence(source, target, 1);
      if (result.value == DependenceResult::HasDependence)
        return "dependent";
      failed |= result.value == DependenceResult::Failure;
    }
  return failed ? "unknown" : "independent";
}

int main() {
  DialectRegistry dialects;
  dialects.insert<AffineDialect, func::FuncDialect>();
  MLIRContext context(dialects);
  auto module = parseSourceFile<ModuleOp>("-", &context);
  if (!module)
    return 1;

  llvm::json::Object results;
  for (auto &op : module->getBody()->getOperations()) {
    auto function = dyn_cast<func::FuncOp>(op);
    if (!function)
      return 1;
    results[function.getSymName()] = classify(function);
  }
  llvm::outs() << llvm::json::Value(std::move(results)) << "\n";
}
