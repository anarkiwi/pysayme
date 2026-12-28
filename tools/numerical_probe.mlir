builtin.module {
  func.func @probe(%n: index, %a: i32, %b: i32, %buf: memref<?xi32>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    scf.for %i = %zero to %n step %one {
      %p = arith.muli %a, %b : i32
      %q = arith.muli %a, %b : i32
      %x = memref.load %buf[%zero] : memref<?xi32>
      %y = arith.addi %p, %q : i32
      %z = arith.addi %x, %y : i32
      memref.store %z, %buf[%i] : memref<?xi32>
    }
    func.return
  }
}
