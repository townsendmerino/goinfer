- **An `int8int8` model on Metal reads all its layer weights from its `.giw`, with no second copy.** The attention q/k/v and the
  MLP gate/up, about half the model, were copied into GPU buffers at load. A `.giw` written from now on lays them out so Metal
  reads them in place, as it does at `int4`. An existing Metal `int8int8` `.giw` still loads, with the copy: delete it and the next
  load writes the new one.
