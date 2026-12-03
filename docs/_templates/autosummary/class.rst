{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

{# The class docstring says what the object is; the constructor's
   arguments are documented in __init__'s docstring, shown as the first
   member. Only the class's own public members are shown: inherited ones
   (for example those of torch.nn.Module) and private ones are left out. #}
.. autoclass:: {{ objname }}
   :class-doc-from: class
   :members:
   :special-members: __init__
   :show-inheritance:
